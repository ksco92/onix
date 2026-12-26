//! Hash-consed structural identity (`DistId`) for candidate pairs in the
//! `ignore_order` distance memo (`Value`'s `PartialEq`, not `ItemKey`).

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use num_bigint::BigInt;

use crate::lcs::mix_float_bits;
use crate::value::{Key, Object, ObjectKey, ObjectKind, ObjectLengths, Value};

use super::IgnoreOrderMemo;

/// A hash-consed structural identity for one side of a candidate pair in the
/// distance memo (`Value`'s `PartialEq`, not [`super::hash::ItemKey`], which
/// ignores the order and repetition the distance reads; issue #31).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DistId(usize);

impl DistId {
    /// The id for the entry at `index` (the interner's only constructor).
    pub(crate) fn new(index: usize) -> Self {
        Self(index)
    }
}

/// Non-plain-`dict` class metadata carried by [`DistNode::Object`] so the
/// distance memo distinguishes classes, instances, and object lengths.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct DistObjectClass {
    kind: ObjectKind,
    identity: Arc<str>,
    lengths: ObjectLengths,
    class_attributes: Box<[Arc<str>]>,
    instance: Option<usize>,
}

/// One entry key inside [`DistNode::Object`].
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum DistObjectKey {
    Str(Key),
    Other(DistId),
}

/// One structural node of a [`Value`] with each child replaced by its [`DistId`],
/// so interning and comparing one container level is `O(arity + bytes)`.
#[derive(Clone, PartialEq, Eq)]
pub(crate) enum DistNode {
    Null,
    Bool(bool),
    Int(i128),
    BigInt(Box<BigInt>),
    /// Signed zero folded; `NaN` leaves are never interned on the value path.
    Float(u64),
    /// A `NaN` inside an [`ObjectKey::Other`], matching `canonical_cmp` by bits.
    KeyNan(u64),
    Str(Box<[u8]>),
    DateTime {
        class: Option<Arc<str>>,
        instant: i64,
    },
    KeyDateTime {
        instant: i64,
        offset: Option<i32>,
    },
    Date {
        class: Option<Arc<str>>,
        ordinal: i64,
    },
    Time {
        class: Option<Arc<str>>,
        aware: bool,
        sort_instant: i64,
    },
    KeyTime {
        sort_instant: i64,
        offset: Option<i32>,
    },
    TimeDelta {
        class: Option<Arc<str>>,
        value: crate::datetime::TimeDelta,
    },
    Array {
        class: Option<Arc<str>>,
        items: Box<[DistId]>,
    },
    Tuple {
        class: Option<Arc<str>>,
        items: Box<[DistId]>,
    },
    Set {
        class: Option<Arc<str>>,
        items: Box<[DistId]>,
    },
    FrozenSet {
        class: Option<Arc<str>>,
        items: Box<[DistId]>,
    },
    Object {
        class: Option<Box<DistObjectClass>>,
        entries: Box<[(DistObjectKey, DistId)]>,
    },
}

/// Hand-written so `Float`/`KeyNan` mix bits through [`mix_float_bits`].
impl Hash for DistNode {
    fn hash<H: Hasher>(&self, state: &mut H) {
        core::mem::discriminant(self).hash(state);
        match self {
            Self::Null => {}
            Self::Bool(b) => b.hash(state),
            Self::Int(i) => i.hash(state),
            Self::BigInt(b) => b.hash(state),
            Self::Float(bits) | Self::KeyNan(bits) => mix_float_bits(*bits).hash(state),
            Self::Str(s) => s.hash(state),
            Self::DateTime { class, instant } => {
                class.hash(state);
                instant.hash(state);
            }
            Self::KeyDateTime { instant, offset } => {
                instant.hash(state);
                offset.hash(state);
            }
            Self::Date { class, ordinal } => {
                class.hash(state);
                ordinal.hash(state);
            }
            Self::Time {
                class,
                aware,
                sort_instant,
            } => {
                class.hash(state);
                aware.hash(state);
                sort_instant.hash(state);
            }
            Self::KeyTime {
                sort_instant,
                offset,
            } => {
                sort_instant.hash(state);
                offset.hash(state);
            }
            Self::TimeDelta { class, value } => {
                class.hash(state);
                value.hash(state);
            }
            Self::Array { class, items }
            | Self::Tuple { class, items }
            | Self::Set { class, items }
            | Self::FrozenSet { class, items } => {
                class.hash(state);
                items.hash(state);
            }
            Self::Object { class, entries } => {
                class.hash(state);
                entries.hash(state);
            }
        }
    }
}

enum DistFrame<'a> {
    Enter(&'a Value, bool),
    Exit(&'a Value, bool),
}

/// Computes `root`'s content-keyed [`DistId`] iteratively (stack-safe on any
/// depth), reusing and populating `memo`'s pinned-node cache on containers.
pub(crate) fn dist_id(root: &Value, memo: &IgnoreOrderMemo) -> DistId {
    if !root.children().is_container() {
        return dist_scalar_id(root, false, memo);
    }
    if let Some(id) = memo.cached_dist_id(root) {
        return id;
    }

    let mut stack = vec![DistFrame::Enter(root, false)];
    let mut results: Vec<DistId> = Vec::new();

    while let Some(frame) = stack.pop() {
        match frame {
            DistFrame::Enter(value, is_key) => {
                if !is_key && let Some(id) = memo.cached_dist_id(value) {
                    results.push(id);
                    continue;
                }
                if !value.children().is_container() {
                    results.push(dist_scalar_id(value, is_key, memo));
                    continue;
                }
                #[cfg(test)]
                memo.record_node_walk();
                stack.push(DistFrame::Exit(value, is_key));
                push_dist_children(value, is_key, &mut stack);
            }
            DistFrame::Exit(value, is_key) => {
                let id = build_dist_node(value, is_key, &mut results, memo);
                if !is_key {
                    memo.cache_dist_id(value, id);
                }
                results.push(id);
            }
        }
    }

    results
        .pop()
        .expect("the walk pushes at least the root's own DistId")
}

fn push_dist_children<'a>(value: &'a Value, is_key: bool, stack: &mut Vec<DistFrame<'a>>) {
    match value {
        Value::Array(items) | Value::Tuple(items) => {
            for item in items.iter().rev() {
                stack.push(DistFrame::Enter(item, is_key));
            }
        }
        Value::Set(items) | Value::FrozenSet(items) => {
            for item in items.iter().rev() {
                stack.push(DistFrame::Enter(item, is_key));
            }
        }
        Value::Object(map) => {
            for (key, val) in map.iter().rev() {
                stack.push(DistFrame::Enter(val, is_key));
                if let ObjectKey::Other(key_val) = key {
                    stack.push(DistFrame::Enter(key_val, true));
                }
            }
        }
        Value::Null
        | Value::Bool(_)
        | Value::Number(_)
        | Value::Str(_)
        | Value::DateTime(_)
        | Value::Date(_)
        | Value::Time(_)
        | Value::TimeDelta(_) => {}
    }
}

fn dist_number_node(n: &crate::value::Number, is_key: bool) -> Option<DistNode> {
    if n.is_f64() {
        let f = n
            .as_f64()
            .expect("Number::is_f64 guarantees as_f64 succeeds");
        if f.is_nan() {
            return is_key.then(|| DistNode::KeyNan(f.to_bits()));
        }
        return Some(DistNode::Float(crate::value::fold_signed_zero(f).to_bits()));
    }
    if let Some(i) = n.as_i128() {
        return Some(DistNode::Int(i));
    }
    Some(DistNode::BigInt(Box::new(
        n.as_big()
            .expect("a non-float Number that overflows i128 is an arbitrary-precision integer")
            .clone(),
    )))
}

fn dist_scalar_id(value: &Value, is_key: bool, memo: &IgnoreOrderMemo) -> DistId {
    let node = match value {
        Value::Null => DistNode::Null,
        Value::Bool(b) => DistNode::Bool(*b),
        Value::Number(n) => match dist_number_node(n, is_key) {
            Some(node) => node,
            None => return memo.fresh_dist_id(),
        },
        Value::Str(s) => DistNode::Str(Box::from(s.as_bytes())),
        Value::DateTime(dt) => {
            if is_key {
                DistNode::KeyDateTime {
                    instant: dt.instant(),
                    offset: dt.utc_offset_seconds(),
                }
            } else {
                DistNode::DateTime {
                    class: dt.class_name_arc(),
                    instant: dt.instant(),
                }
            }
        }
        Value::Date(date) => DistNode::Date {
            class: if is_key { None } else { date.class_name_arc() },
            ordinal: date.ordinal(),
        },
        Value::Time(time) => {
            if is_key {
                DistNode::KeyTime {
                    sort_instant: time.sort_instant(),
                    offset: time.utc_offset_seconds(),
                }
            } else {
                DistNode::Time {
                    class: time.class_name_arc(),
                    aware: time.utc_offset_seconds().is_some(),
                    sort_instant: time.sort_instant(),
                }
            }
        }
        Value::TimeDelta(td) => DistNode::TimeDelta {
            class: if is_key { None } else { td.class_name_arc() },
            value: td.value(),
        },
        Value::Array(_)
        | Value::Tuple(_)
        | Value::Set(_)
        | Value::FrozenSet(_)
        | Value::Object(_) => unreachable!("dist_scalar_id is only called on scalar leaves"),
    };
    memo.intern_dist(node)
}

fn build_dist_node(
    value: &Value,
    is_key: bool,
    results: &mut Vec<DistId>,
    memo: &IgnoreOrderMemo,
) -> DistId {
    let node = match value {
        Value::Array(items) => {
            let start = results.len() - items.len();
            DistNode::Array {
                class: if is_key { None } else { items.class_name_arc() },
                items: results.drain(start..).collect(),
            }
        }
        Value::Tuple(items) => {
            let start = results.len() - items.len();
            DistNode::Tuple {
                class: if is_key { None } else { items.class_name_arc() },
                items: results.drain(start..).collect(),
            }
        }
        Value::Set(items) => {
            let start = results.len() - items.len();
            DistNode::Set {
                class: if is_key { None } else { items.type_name_arc() },
                items: results.drain(start..).collect(),
            }
        }
        Value::FrozenSet(items) => {
            let start = results.len() - items.len();
            DistNode::FrozenSet {
                class: if is_key { None } else { items.type_name_arc() },
                items: results.drain(start..).collect(),
            }
        }
        Value::Object(map) => return build_dist_object_node(map, is_key, results, memo),
        Value::Null
        | Value::Bool(_)
        | Value::Number(_)
        | Value::Str(_)
        | Value::DateTime(_)
        | Value::Date(_)
        | Value::Time(_)
        | Value::TimeDelta(_) => unreachable!("build_dist_node is only called on containers"),
    };
    memo.intern_dist(node)
}

fn build_dist_object_node(
    map: &Object,
    is_key: bool,
    results: &mut Vec<DistId>,
    memo: &IgnoreOrderMemo,
) -> DistId {
    let child_count = map.len()
        + map
            .keys()
            .filter(|key| matches!(key, ObjectKey::Other(_)))
            .count();
    let start = results.len() - child_count;
    if !is_key && map.kind() == ObjectKind::Failed && map.instance().is_none() {
        results.truncate(start);
        return memo.fresh_dist_id();
    }

    let mut child_ids = results.drain(start..);
    let entries: Box<[(DistObjectKey, DistId)]> = map
        .keys()
        .map(|key| {
            let dist_key = match key {
                ObjectKey::Str(s) => DistObjectKey::Str(s.clone()),
                ObjectKey::Other(_) => DistObjectKey::Other(
                    child_ids.next().expect("each Other key pushed one DistId"),
                ),
            };
            let dist_val = child_ids
                .next()
                .expect("each entry value pushed one DistId");
            (dist_key, dist_val)
        })
        .collect();

    let class = if is_key {
        None
    } else {
        map.class_identity().map(|identity| {
            Box::new(DistObjectClass {
                kind: map.kind(),
                identity: Arc::clone(identity),
                lengths: map.lengths(),
                class_attributes: Box::from(map.class_attributes()),
                instance: map.instance(),
            })
        })
    };

    memo.intern_dist(DistNode::Object { class, entries })
}
