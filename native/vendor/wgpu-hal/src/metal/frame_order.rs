//! Earth Online change: one submission's command buffers in another order, by the labels of
//! their passes (eo-render `frame_order.rs` holds the table and cuts the frame into buffers).
//!
//! A buffer only ever moves whole, and only when its passes are the one named and nothing
//! else, the pass it goes before is there once, every pass it would cross is on the move's
//! list, and no copy, clear or structure build it would cross touches anything the moved
//! pass binds. Anything else keeps the order the buffers were given in. With no table
//! nothing is noted and nothing moves.

use alloc::{string::String, vec::Vec};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex,
};

/// The buffer whose one pass is `what` goes right before the buffer that begins with `before`.
/// Copies right behind it that touch what it uses (its readback) go with it.
pub struct Move {
    pub what: &'static str,
    pub before: &'static str,
    /// The only passes it may cross: each shares no resource with it that either writes.
    pub cross: &'static [&'static str],
}

/// What a buffer holds, as far as moving it goes.
#[derive(Clone, Debug, Default)]
pub struct Held {
    pub passes: Vec<String>,
    /// The buffers, textures and structures that compute passes bound.
    pub bound: Vec<usize>,
    /// Those that copies, clears and structure builds read or wrote.
    pub copied: Vec<usize>,
    /// A pass bound an array of resources, which `bound` does not spell out.
    pub loose: bool,
    /// The caller encoded into the Metal buffer itself: nothing is known about that work.
    pub other: bool,
}

impl Held {
    /// The passes that are not wgpu's own.
    fn own(&self) -> impl Iterator<Item = &str> {
        self.passes
            .iter()
            .map(String::as_str)
            .filter(|l| !l.starts_with("(wgpu internal)"))
    }

    fn empty(&self) -> bool {
        self.passes.is_empty() && self.copied.is_empty() && !self.other
    }

    /// Whether the work here that is not a pass may touch what `moved` uses.
    fn shares(&self, moved: &[&Held]) -> bool {
        self.other
            || self.copied.iter().any(|r| {
                moved
                    .iter()
                    .any(|m| m.loose || m.bound.contains(r) || m.copied.contains(r))
            })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The submission has no such pass.
    Absent,
    Moved,
    /// It already stands where it would go.
    InPlace,
    /// The pass it goes before is not there.
    NoAnchor,
    /// A label of the move stands twice.
    Twice,
    /// The pass does not have its buffer to itself, or the anchor does not begin its buffer.
    NotAlone,
    /// This pass, which the list does not name, stands in between.
    Unknown(String),
    /// A copy, clear or build in between may touch what the moved pass uses.
    Shared,
}

fn one(order: &[usize], held: &[Held], label: &str) -> Result<Option<usize>, Outcome> {
    let mut found = None;
    for (at, &b) in order.iter().enumerate() {
        for l in held[b].own() {
            if l == label {
                if found.is_some() {
                    return Err(Outcome::Twice);
                }
                found = Some(at);
            }
        }
    }
    Ok(found)
}

fn apply(order: &mut Vec<usize>, held: &[Held], m: &Move) -> Outcome {
    let from = match one(order, held, m.what) {
        Ok(Some(at)) => at,
        Ok(None) => return Outcome::Absent,
        Err(e) => return e,
    };
    let to = match one(order, held, m.before) {
        Ok(Some(at)) => at,
        Ok(None) => return Outcome::NoAnchor,
        Err(e) => return e,
    };
    if held[order[from]].own().count() != 1 || held[order[to]].own().next() != Some(m.before) {
        return Outcome::NotAlone;
    }
    // Buffers without anything in them go along: they are wgpu's for the buffer that follows.
    let lead = |at: usize| {
        let mut first = at;
        while first > 0 && held[order[first - 1]].empty() {
            first -= 1;
        }
        first
    };
    // wgpu ends the pass's buffer with the pass: the copies recorded behind it stand in the next.
    let mut end = from + 1;
    while end < order.len() && end != to {
        let next = &held[order[end]];
        if next.own().next().is_some() || next.other || !next.shares(&[&held[order[from]]]) {
            break;
        }
        end += 1;
    }
    let (start, target) = (lead(from), lead(to));
    if target == end || target == start {
        return Outcome::InPlace;
    }
    let crossed = if target < start {
        target..start
    } else {
        end..target
    };
    let moved: Vec<&Held> = order[start..end].iter().map(|&b| &held[b]).collect();
    for &b in &order[crossed] {
        if let Some(l) = held[b].own().find(|l| !m.cross.contains(l)) {
            return Outcome::Unknown(l.into());
        }
        if held[b].shares(&moved) {
            return Outcome::Shared;
        }
    }
    let unit: Vec<usize> = order.drain(start..end).collect();
    let at = if target < start { target } else { target - unit.len() };
    order.splice(at..at, unit);
    Outcome::Moved
}

/// The order to submit in, as indices into `held`, and what each move did.
pub fn plan(held: &[Held], moves: &[Move]) -> (Vec<usize>, Vec<Outcome>) {
    let mut order: Vec<usize> = (0..held.len()).collect();
    let did = moves.iter().map(|m| apply(&mut order, held, m)).collect();
    (order, did)
}

/// The order for a submission's buffers when some were never made (`--lazy-command-buffers`:
/// an encoding without a command has none). Those stay right behind the made buffer they
/// followed; the made ones are planned as `plan` does. `None`: one that was never made holds
/// work of its own (it joined the buffer before, `--merge-command-buffers`), so none moves.
pub fn arrange(
    held: &[Held],
    made: &[bool],
    planned: impl FnOnce(&[Held]) -> Vec<usize>,
) -> Option<Vec<usize>> {
    if held.iter().zip(made).any(|(h, made)| !made && !h.empty()) {
        return None;
    }
    let owners: Vec<usize> = (0..held.len()).filter(|&i| made[i]).collect();
    let own: Vec<Held> = owners.iter().map(|&i| held[i].clone()).collect();
    let mut out: Vec<usize> = (0..owners.first().copied().unwrap_or(held.len())).collect();
    for j in planned(&own) {
        let end = owners.get(j + 1).copied().unwrap_or(held.len());
        out.extend(owners[j]..end);
    }
    Some(out)
}

/// What one move has done since its table was set.
#[derive(Clone, Debug, Default)]
pub struct Count {
    pub what: &'static str,
    pub moved: u64,
    pub in_place: u64,
    pub no_anchor: u64,
    pub twice: u64,
    pub not_alone: u64,
    pub unknown: u64,
    pub shared: u64,
    pub last_unknown: String,
}

static ON: AtomicBool = AtomicBool::new(false);
static JOINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A submission kept its order because an encoding joined the buffer before it
/// (`--merge-command-buffers`).
pub(super) fn kept_joined() {
    JOINED.fetch_add(1, Ordering::Relaxed);
}

pub fn joined() -> u64 {
    JOINED.load(Ordering::Relaxed)
}
static TABLE: Mutex<(&[Move], Vec<Count>)> = Mutex::new((&[], Vec::new()));

/// The moves of every later submission; none: submissions go as they are given.
pub fn set(moves: &'static [Move]) {
    let mut table = TABLE.lock().unwrap();
    if core::ptr::eq(table.0, moves) {
        return;
    }
    let counts = moves
        .iter()
        .map(|m| Count {
            what: m.what,
            ..Count::default()
        })
        .collect();
    *table = (moves, counts);
    ON.store(!moves.is_empty(), Ordering::Relaxed);
}

/// Whether encodings note what they hold.
pub(super) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub fn counts() -> Vec<Count> {
    TABLE.lock().unwrap().1.clone()
}

/// The order for one submission, counted.
pub(super) fn submission(held: &[Held]) -> Vec<usize> {
    let mut table = TABLE.lock().unwrap();
    let (moves, counts) = &mut *table;
    let (order, did) = plan(held, moves);
    for (count, did) in counts.iter_mut().zip(did) {
        match did {
            Outcome::Absent => {}
            Outcome::Moved => count.moved += 1,
            Outcome::InPlace => count.in_place += 1,
            Outcome::NoAnchor => count.no_anchor += 1,
            Outcome::Twice => count.twice += 1,
            Outcome::NotAlone => count.not_alone += 1,
            Outcome::Unknown(label) => {
                count.unknown += 1;
                count.last_unknown = label;
            }
            Outcome::Shared => count.shared += 1,
        }
    }
    order
}
