//! The per-diff caches `ignore_order` pairing shares across one run:
//! container-pair distances, hash-consed structural and equivalence keys,
//! per-node caches, tuple digests for list-item matching, and set-member
//! digests for set/frozenset comparison. See `docs/design/ignore-order.md`'s
//! "Distance memo" section for the caching rationale, soundness condition,
//! and digest rules.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use crate::diff::{Resolution, Resolver};
use crate::value::Value;

use super::dist_id::{DistId, DistNode};
use super::fxhash::HashMap;
use super::hash::{
    ItemKey, ItemKeyId, ItemKeyNode, MemberContent, MemberHashKey, NodeId, PyHashKey, RepId,
    TupleId,
};

/// A `(removed, added)` container-pair cache key; see [`DistId`].
type DistanceKey = (DistId, DistId);

/// One cached container-pair measurement: its rough distance and the
/// `count_diff_leaves` numerator it was computed from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CachedDistance {
    pub(crate) distance: f64,
    pub(crate) diff_length: usize,
}

/// Cached `item_key_id` output for one pinned container node.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CachedItemKey {
    pub(crate) id: ItemKeyId,
    pub(crate) tuple_id: Option<TupleId>,
}

/// An interned hashable tuple's digest in whichever representation a caller
/// has requested: default-path `set_member_digest` reads `key`, `ignore_order`
/// pairing reads `id`, and each converts lazily if the other ran first.
struct TupleDigestEntry {
    key: Option<ItemKey>,
    id: Option<ItemKeyId>,
}

/// A pinned `&Value`'s address, avalanched before `FxHash` because `Value`
/// alignments leave low bits zero.
#[derive(Clone, Copy, PartialEq, Eq)]
struct NodePtr(usize);

impl NodePtr {
    fn of(value: &Value) -> Self {
        Self(std::ptr::from_ref(value) as usize)
    }
}

impl Hash for NodePtr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        crate::lcs::mix_float_bits(self.0 as u64).hash(state);
    }
}

/// Per-node properties cached for the duration of one `ignore_order` diff,
/// where both root trees and every cached [`Resolution`] remain pinned.
#[derive(Default, Clone, Copy)]
struct NodeEntry {
    height: Option<usize>,
    rough_length: Option<usize>,
    item_length: Option<usize>,
    item_key: Option<CachedItemKey>,
    dist_id: Option<DistId>,
}

struct PinnedNodesGuard<'a, 'r> {
    memo: &'a IgnoreOrderMemo<'r>,
}

impl Drop for PinnedNodesGuard<'_, '_> {
    fn drop(&mut self) {
        *self.memo.node_cache.borrow_mut() = None;
    }
}

/// The per-diff caches described in `docs/design/ignore-order.md`'s
/// "Distance memo" section: pairwise container distances, hash-consed
/// item/distance keys, per-node caches, tuple digests, and set-member
/// digests, scoped to one diff run. Distance keys compare and hash in `O(1)`
/// via interned [`DistId`]s; `ItemKeyNode`/`DistNode` intern one container
/// level at a time; `MemberContent` keys compare by a full-tree walk (no
/// `Hash`); a `PyHashKey` lookup makes `O(log n)` comparisons of the probed
/// key's element bytes, a nested tuple comparing as one id; a big-integer
/// leaf costs `O(digits)` per lookup; `super::fxhash`'s doc enumerates each
/// table's cost.
pub(crate) struct IgnoreOrderMemo<'r> {
    cache: RefCell<HashMap<DistanceKey, CachedDistance>>,
    /// Interns each 1-level `ItemKeyNode` to its [`ItemKeyId`] (`ignore_order=true` only).
    item_key_intern: RefCell<HashMap<ItemKeyNode, ItemKeyId>>,
    /// Interned `ItemKeyNode`s indexed by [`ItemKeyId::index`].
    item_key_nodes: RefCell<Vec<ItemKeyNode>>,
    /// Interns each 1-level structural `DistNode` to its [`DistId`] (`ignore_order=true` only).
    dist_intern: RefCell<HashMap<DistNode, DistId>>,
    /// Next unique [`DistId`], shared by interned nodes, `NaN` leaves, and
    /// uninstanced `Failed` objects.
    next_dist_id: Cell<usize>,
    /// Pinned-node side cache, active only while `with_pinned_nodes` holds a guard.
    node_cache: RefCell<Option<HashMap<NodePtr, NodeEntry>>>,
    /// Interns each hashable-tuple identity to its digest, shared across the run.
    tuple_ids: RefCell<BTreeMap<PyHashKey, TupleId>>,
    /// The digest assigned to each interned identity, indexed by
    /// [`TupleId::index`].
    tuple_digests: RefCell<Vec<TupleDigestEntry>>,
    /// Set-member Python-equality cache.
    node_table: RefCell<BTreeMap<MemberHashKey, (NodeId, RepId)>>,
    /// Set-member content interning.
    member_content: RefCell<BTreeMap<MemberContent, RepId>>,
    /// The caller's resolver (see [`crate::diff::diff_with_resolver`]), and
    /// what it returned for each token identity it was called with.
    resolver: RefCell<Option<&'r mut Resolver<'r>>>,
    resolutions: RefCell<BTreeMap<Box<str>, Option<Resolution<'r>>>>,
    /// True once the depth pre-pass sees an opaque or cycle token.
    token_seen: Cell<bool>,
    enabled: bool,
    /// Count of [`Self::put`] calls, not just distinct entries: the
    /// signal that rises if a caller recomputes a distance instead of
    /// reusing the cache. Test-only.
    #[cfg(test)]
    puts: Cell<usize>,
    /// Count of container-node cache-miss visits plus list-level diff entries.
    /// Test-only: pins linear scaling on deep chains and combs.
    #[cfg(test)]
    node_walks: Cell<usize>,
}

impl<'r> IgnoreOrderMemo<'r> {
    /// A live cache (production path).
    pub(crate) fn new() -> Self {
        Self {
            cache: RefCell::new(HashMap::default()),
            item_key_intern: RefCell::new(HashMap::default()),
            item_key_nodes: RefCell::new(Vec::new()),
            dist_intern: RefCell::new(HashMap::default()),
            next_dist_id: Cell::new(0),
            node_cache: RefCell::new(None),
            tuple_ids: RefCell::new(BTreeMap::new()),
            tuple_digests: RefCell::new(Vec::new()),
            node_table: RefCell::new(BTreeMap::new()),
            member_content: RefCell::new(BTreeMap::new()),
            resolver: RefCell::new(None),
            resolutions: RefCell::new(BTreeMap::new()),
            token_seen: Cell::new(false),
            enabled: true,
            #[cfg(test)]
            puts: Cell::new(0),
            #[cfg(test)]
            node_walks: Cell::new(0),
        }
    }

    /// A cache that never stores or reads, so a caller can run the same
    /// code path with memoization off.
    #[cfg(test)]
    pub(crate) fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// A live memo that compares a token as the value `resolver` returns for
    /// it.
    pub(crate) fn with_resolver(resolver: &'r mut Resolver<'r>) -> Self {
        Self {
            resolver: RefCell::new(Some(resolver)),
            ..Self::new()
        }
    }

    /// Activates the per-node address cache while `active` is set, clearing it
    /// on return or unwind; callers must keep every `&Value` passed to `self`
    /// pinned for the duration of `f`.
    pub(crate) fn with_pinned_nodes<R>(&self, active: bool, f: impl FnOnce() -> R) -> R {
        if !active {
            return f();
        }
        *self.node_cache.borrow_mut() = Some(HashMap::default());
        let _guard = PinnedNodesGuard { memo: self };
        f()
    }

    /// Records that the depth pre-pass encountered an opaque or cycle token.
    pub(crate) fn mark_token_seen(&self) {
        self.token_seen.set(true);
    }

    /// Whether token resolution can trigger inside a `Report`-free trial walk:
    /// `false` when no resolver is attached, or when a pinned-node depth
    /// pre-pass has seen no tokens in the diffed inputs.
    pub(crate) fn may_resolve_tokens(&self) -> bool {
        self.resolver.borrow().is_some()
            && (self.node_cache.borrow().is_none() || self.token_seen.get())
    }

    /// Whether the pair `(a, b)` reports nothing without a walk: the identical
    /// Python object on both sides, or a cycle token on the first, as
    /// `DeepDiff`'s `t1 is t2` and `parents_ids` checks skip them.
    pub(crate) fn skips(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Object(x), Value::Object(y)) if x.same_instance(y) => true,
            (Value::Object(x), _) => x.is_cycle(),
            _ => false,
        }
    }

    /// The value the diff compares in place of the token `value` against
    /// `other`, `None` when `value` is not a token or stays one. A cycle
    /// token resolves only against an object of the class it points back
    /// at, unless `any_other` is set.
    pub(crate) fn resolve(
        &self,
        value: &Value,
        other: &Value,
        any_other: bool,
    ) -> Option<Resolution<'r>> {
        let Value::Object(token) = value else {
            return None;
        };
        let identity = token.token_identity()?;
        let known = self.resolutions.borrow().get(identity).cloned();
        let resolution = known.unwrap_or_else(|| {
            let resolution = self
                .resolver
                .borrow_mut()
                .as_mut()
                .and_then(|resolver| resolver(identity));
            self.resolutions
                .borrow_mut()
                .insert(Box::from(identity), resolution.clone());
            resolution
        })?;
        if token.is_cycle() && !any_other && !crate::value::same_class(&resolution, other) {
            return None;
        }
        Some(resolution)
    }

    /// Whether distance memoization is live for this run; a candidate
    /// pair is cached only when both sides are containers
    /// ([`Self::is_container_key`]).
    pub(crate) fn caching_enabled(&self) -> bool {
        self.enabled
    }

    /// The number of distinct container-pair distances currently memoized.
    #[cfg(test)]
    pub(crate) fn cache_len(&self) -> usize {
        self.cache.borrow().len()
    }

    /// The number of times [`Self::put`] has run. Test-only.
    #[cfg(test)]
    pub(crate) fn put_count(&self) -> usize {
        self.puts.get()
    }

    /// Records one container-node cache-miss visit or list-level diff entry. Test-only.
    #[cfg(test)]
    pub(crate) fn record_node_walk(&self) {
        self.node_walks.set(self.node_walks.get() + 1);
    }

    /// Total container-node cache-miss visits and list-level diff entries. Test-only.
    #[cfg(test)]
    pub(crate) fn node_walk_count(&self) -> usize {
        self.node_walks.get()
    }

    /// The cached distance entry for `key`, if present.
    pub(crate) fn get(&self, key: &DistanceKey) -> Option<CachedDistance> {
        self.cache.borrow().get(key).copied()
    }

    /// Records `value` for `key`.
    pub(crate) fn put(&self, key: DistanceKey, value: CachedDistance) {
        #[cfg(test)]
        self.puts.set(self.puts.get() + 1);
        self.cache.borrow_mut().insert(key, value);
    }

    /// Interns one 1-level [`ItemKeyNode`] to its [`ItemKeyId`].
    pub(crate) fn intern_item_key(&self, node: ItemKeyNode) -> ItemKeyId {
        if let Some(&id) = self.item_key_intern.borrow().get(&node) {
            return id;
        }
        let mut nodes = self.item_key_nodes.borrow_mut();
        let id = ItemKeyId::new(nodes.len());
        nodes.push(node.clone());
        self.item_key_intern.borrow_mut().insert(node, id);
        id
    }

    /// Whether `id` represents a container (list/tuple/dict/custom object) rather
    /// than a scalar, set, or opaque token — the kinds whose distance runs a
    /// recursive trial diff and is worth memoizing.
    pub(crate) fn is_container_key(&self, id: ItemKeyId) -> bool {
        matches!(
            self.item_key_nodes.borrow()[id.index()],
            ItemKeyNode::List(_)
                | ItemKeyNode::Tuple(_)
                | ItemKeyNode::Dict(_)
                | ItemKeyNode::Object(..)
        )
    }

    /// Allocates a fresh unique [`DistId`] without inserting into `dist_intern`
    /// (for values that never equal another occurrence, such as `NaN`).
    pub(crate) fn fresh_dist_id(&self) -> DistId {
        let id = self.next_dist_id.get();
        self.next_dist_id.set(id + 1);
        DistId::new(id)
    }

    /// Interns one 1-level structural [`DistNode`] to its [`DistId`].
    pub(crate) fn intern_dist(&self, node: DistNode) -> DistId {
        let mut intern = self.dist_intern.borrow_mut();
        if let Some(&id) = intern.get(&node) {
            return id;
        }
        let id = self.fresh_dist_id();
        intern.insert(node, id);
        id
    }

    fn read_node<T>(&self, value: &Value, get: impl FnOnce(&NodeEntry) -> Option<T>) -> Option<T> {
        self.node_cache
            .borrow()
            .as_ref()
            .and_then(|map| map.get(&NodePtr::of(value)).and_then(get))
    }

    fn write_node(&self, value: &Value, set: impl FnOnce(&mut NodeEntry)) {
        if let Some(map) = self.node_cache.borrow_mut().as_mut() {
            set(map.entry(NodePtr::of(value)).or_default());
        }
    }

    pub(crate) fn cached_height(&self, value: &Value) -> Option<usize> {
        self.read_node(value, |entry| entry.height)
    }

    pub(crate) fn cache_height(&self, value: &Value, height: usize) {
        self.write_node(value, |entry| entry.height = Some(height));
    }

    pub(crate) fn cached_rough_length(&self, value: &Value) -> Option<usize> {
        self.read_node(value, |entry| entry.rough_length)
    }

    pub(crate) fn cache_rough_length(&self, value: &Value, length: usize) {
        self.write_node(value, |entry| entry.rough_length = Some(length));
    }

    pub(crate) fn cached_item_length(&self, value: &Value) -> Option<usize> {
        self.read_node(value, |entry| entry.item_length)
    }

    pub(crate) fn cache_item_length(&self, value: &Value, length: usize) {
        self.write_node(value, |entry| entry.item_length = Some(length));
    }

    pub(crate) fn cached_item_key(&self, value: &Value) -> Option<CachedItemKey> {
        self.read_node(value, |entry| entry.item_key)
    }

    pub(crate) fn cache_item_key(&self, value: &Value, key: CachedItemKey) {
        self.write_node(value, |entry| entry.item_key = Some(key));
    }

    pub(crate) fn cached_dist_id(&self, value: &Value) -> Option<DistId> {
        self.read_node(value, |entry| entry.dist_id)
    }

    pub(crate) fn cache_dist_id(&self, value: &Value, id: DistId) {
        self.write_node(value, |entry| entry.dist_id = Some(id));
    }

    /// Materializes a hashable tuple's [`ItemKey`] from its interned [`ItemKeyId`].
    fn materialize_tuple_item_key(&self, id: ItemKeyId) -> ItemKey {
        let node = self.item_key_nodes.borrow()[id.index()].clone();
        match node {
            ItemKeyNode::Scalar(scalar) => ItemKey::Scalar(scalar),
            ItemKeyNode::Tuple(children) => ItemKey::Tuple(Rc::new(
                children
                    .iter()
                    .map(|&child| self.materialize_tuple_item_key(child))
                    .collect(),
            )),
            _ => {
                unreachable!("tuple_digests only holds hashable tuples (scalars and nested tuples)")
            }
        }
    }

    /// Interns a hashable tuple's [`ItemKey`] into `item_key_intern`.
    fn intern_tuple_item_key(&self, key: &ItemKey) -> ItemKeyId {
        let node = match key {
            ItemKey::Scalar(scalar) => ItemKeyNode::Scalar(scalar.clone()),
            ItemKey::Tuple(children) => {
                let mut ids: Vec<ItemKeyId> = children
                    .iter()
                    .map(|child| self.intern_tuple_item_key(child))
                    .collect();
                ids.sort_unstable();
                ids.dedup();
                ItemKeyNode::Tuple(ids.into_boxed_slice())
            }
            _ => {
                unreachable!("tuple_digests only holds hashable tuples (scalars and nested tuples)")
            }
        };
        self.intern_item_key(node)
    }

    fn get_or_insert_tuple<T>(
        &self,
        key: PyHashKey,
        read_existing: impl FnOnce(&TupleDigestEntry) -> Option<T>,
        convert_existing: impl FnOnce(TupleId) -> T,
        compute: impl FnOnce() -> (T, TupleDigestEntry),
    ) -> (TupleId, T) {
        if let Some(id) = self.tuple_ids.borrow().get(&key).copied() {
            let hit = read_existing(&self.tuple_digests.borrow()[id.index()]);
            return (id, hit.unwrap_or_else(|| convert_existing(id)));
        }
        let (value, entry) = compute();
        let mut digests = self.tuple_digests.borrow_mut();
        let id = TupleId::new(digests.len());
        digests.push(entry);
        self.tuple_ids.borrow_mut().insert(key, id);
        (id, value)
    }

    /// Interns a hashable tuple's Python equality identity and returns its
    /// id together with its [`ItemKey`] digest, computing it on a first sighting.
    pub(crate) fn tuple_digest(
        &self,
        key: PyHashKey,
        compute: impl FnOnce() -> ItemKey,
    ) -> (TupleId, ItemKey) {
        self.get_or_insert_tuple(
            key,
            |entry| entry.key.clone(),
            |id| {
                let key_id = self.tuple_digests.borrow()[id.index()]
                    .id
                    .expect("every tuple_digests entry has either key or id");
                let item_key = self.materialize_tuple_item_key(key_id);
                self.tuple_digests.borrow_mut()[id.index()].key = Some(item_key.clone());
                item_key
            },
            || {
                let computed = compute();
                (
                    computed.clone(),
                    TupleDigestEntry {
                        key: Some(computed),
                        id: None,
                    },
                )
            },
        )
    }

    /// [`Self::tuple_digest`] for the hash-consed `ignore_order` path, returning
    /// the interned [`ItemKeyId`] instead of an [`ItemKey`] tree.
    pub(crate) fn tuple_digest_id(
        &self,
        key: PyHashKey,
        compute: impl FnOnce() -> ItemKeyId,
    ) -> (TupleId, ItemKeyId) {
        self.get_or_insert_tuple(
            key,
            |entry| entry.id,
            |id| {
                let item_key = self.tuple_digests.borrow()[id.index()]
                    .key
                    .clone()
                    .expect("every tuple_digests entry has either key or id");
                let key_id = self.intern_tuple_item_key(&item_key);
                self.tuple_digests.borrow_mut()[id.index()].id = Some(key_id);
                key_id
            },
            || {
                let computed = compute();
                (
                    computed,
                    TupleDigestEntry {
                        key: None,
                        id: Some(computed),
                    },
                )
            },
        )
    }

    /// Interns one set-member content identity to its [`RepId`]: the id
    /// already assigned to an equal [`MemberContent`], or a fresh one.
    pub(crate) fn content_rep(&self, content: MemberContent) -> RepId {
        let mut map = self.member_content.borrow_mut();
        if let Some(&id) = map.get(&content) {
            return id;
        }
        let id = RepId::new(map.len());
        map.insert(content, id);
        id
    }

    /// The Python-equality half of [`super::hash::set_member_digest`]: the
    /// `(NodeId, RepId)` of the container Python-equal to `key` hashed
    /// earlier in the run, or a fresh pair on a miss.
    pub(crate) fn member_rep(
        &self,
        key: MemberHashKey,
        content: impl FnOnce() -> MemberContent,
    ) -> (NodeId, RepId) {
        if let Some(&pair) = self.node_table.borrow().get(&key) {
            return pair;
        }
        let rep = self.content_rep(content());
        let node = NodeId::new(self.node_table.borrow().len());
        self.node_table.borrow_mut().insert(key, (node, rep));
        (node, rep)
    }
}
