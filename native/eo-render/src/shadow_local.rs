//! `--local-shadow-updates` (off by default): a write drops only the virtual sun
//! pages whose casters it can change. A page's static half draws the city's own
//! vertices, indices, objects, groups and far-cell flags, by position alone
//! (look_shadow_draw.wgsl `shadow_vs`); props, people, cars and plants are
//! drawn into the posed half every frame.
//!
//! - A write of textures, prop records or other streamed bytes keeps the pages.
//! - A rewrite of moved vertices (doors, lifts, gates, hands) drops the pages
//!   under its old and new places; with the same places (a new colour) none.
//!   The first rewrite of a range has no old place, so it drops all. A write
//!   names vertices, not triangles: a triangle with a moved corner reaches its
//!   other corners, written elsewhere or not at all, so the box is widened by
//!   the part's own longest edge: at most the diagonal of what is written, the
//!   largest seen for that range. A part is written with its own triangles.
//! - Every other change of the city drops all, as before.
//!
//! Lab toggle `local_shadow_updates`.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::scene::Vertex;

static ASKED: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ASKED.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(crate::facade::last_switch(&args, "--local-shadow-updates", "--no-local-shadow-updates"))
    })
}

pub fn accepts(arg: &str) -> bool {
    arg == "--local-shadow-updates" || arg == "--no-local-shadow-updates"
}

pub fn asked() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests.
pub fn set_asked(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

pub fn on() -> bool {
    crate::lab::toggle_bool("local_shadow_updates", asked())
}

/// A world box, low corner and high.
pub(crate) type Bounds = [[f32; 3]; 2];

#[derive(Debug, PartialEq)]
pub(crate) enum Change {
    /// Every vertex is where the pages already have it.
    Same,
    /// Only casters within this box (old and new places) changed.
    Within(Bounds),
    /// Where the old vertices were is not known.
    Unknown,
}

/// The places the last rewrite of each range left its vertices at.
#[derive(Default)]
pub(crate) struct Placed {
    ranges: BTreeMap<u32, Part>,
}

struct Part {
    places: Vec<[u32; 3]>,
    /// No edge of its triangles is longer: the longest diagonal its places have had.
    edge: f32,
}

/// The diagonal of the box round `places`.
fn diagonal(places: &[[u32; 3]]) -> f32 {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in places {
        for k in 0..3 {
            lo[k] = lo[k].min(f32::from_bits(p[k]));
            hi[k] = hi[k].max(f32::from_bits(p[k]));
        }
    }
    (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f32>().sqrt()
}

/// Ranges remembered at most; past it they are learnt again.
const RANGES: usize = 4096;

impl Placed {
    /// Some other writer changed `count` vertices from `at`.
    pub fn forget(&mut self, at: u32, count: u32) {
        if self.ranges.is_empty() {
            return;
        }
        let end = u64::from(at) + u64::from(count);
        self.ranges.retain(|&from, part| u64::from(from) >= end || u64::from(from) + part.places.len() as u64 <= u64::from(at));
    }

    /// `vertices` are about to be written from `at`.
    pub fn write(&mut self, at: u32, vertices: &[Vertex]) -> Change {
        if vertices.is_empty() {
            return Change::Same;
        }
        if vertices.iter().any(|v| !v.pos.iter().all(|x| x.is_finite())) {
            self.forget(at, vertices.len() as u32);
            return Change::Unknown;
        }
        let places: Vec<[u32; 3]> = vertices.iter().map(|v| v.pos.map(f32::to_bits)).collect();
        if let Some(part) = self.ranges.get_mut(&at).filter(|part| part.places.len() == places.len()) {
            if part.places == places {
                return Change::Same;
            }
            part.edge = part.edge.max(diagonal(&places));
            let edge = part.edge;
            let old = &mut part.places;
            // the vertices that moved, where they were and where they go
            let mut b = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
            for (was, is) in old.iter().zip(&places).filter(|(a, b)| a != b) {
                for p in [was, is] {
                    for k in 0..3 {
                        let x = f32::from_bits(p[k]);
                        b[0][k] = b[0][k].min(x - edge);
                        b[1][k] = b[1][k].max(x + edge);
                    }
                }
            }
            *old = places;
            return Change::Within(b);
        }
        self.forget(at, places.len() as u32);
        if self.ranges.len() >= RANGES {
            self.ranges.clear();
        }
        self.ranges.insert(at, Part { edge: diagonal(&places), places });
        Change::Unknown
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(x: f32, color: u32) -> [Vertex; 3] {
        [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 2.0, 0.5]].map(|pos| Vertex { pos, normal: 0, color })
    }

    #[test]
    fn a_rewrite_names_only_what_it_can_change() {
        let mut placed = Placed::default();
        assert_eq!(placed.write(10, &part(0.0, 1)), Change::Unknown, "no old place yet");
        assert_eq!(placed.write(10, &part(0.0, 1)), Change::Same);
        assert_eq!(placed.write(10, &part(0.0, 7)), Change::Same, "a colour moves no shadow");
        // the part's diagonal (its own longest edge at most) round what moved
        let edge = (1.0f32 + 4.0 + 0.25).sqrt();
        let around = |a: [f32; 3], b: [f32; 3], e: f32| Change::Within([a.map(|x| x - e), b.map(|x| x + e)]);
        assert_eq!(placed.write(10, &part(30.0, 7)), around([0.0, 0.0, 0.0], [31.0, 2.0, 0.5], edge), "old and new places, an edge around");
        // one corner moves: its box reaches the two that stayed, an edge away
        let mut bent = part(30.0, 7);
        bent[1].pos = [31.0, 1.0, 0.0];
        assert_eq!(placed.write(10, &bent), around([31.0, 0.0, 0.0], [31.0, 1.0, 0.0], edge));
        assert_eq!(placed.write(10, &part(30.0, 7)), around([31.0, 0.0, 0.0], [31.0, 1.0, 0.0], edge));
        // a part that was folded to a point when first seen is as large as it has been
        let folded = [Vertex { pos: [1.0; 3], normal: 0, color: 0 }; 3];
        assert_eq!(placed.write(40, &folded), Change::Unknown);
        assert_eq!(placed.write(40, &part(0.0, 0)), around([0.0, 0.0, 0.0], [1.0, 2.0, 1.0], edge));
        assert_eq!(placed.write(40, &folded), around([0.0, 0.0, 0.0], [1.0, 2.0, 1.0], edge));
        // another writer over one of its vertices: the old place is gone
        placed.forget(12, 4);
        assert_eq!(placed.write(10, &part(30.0, 7)), Change::Unknown);
        // writes beside it, on either side, leave it known
        placed.forget(13, 4);
        placed.forget(0, 10);
        assert_eq!(placed.write(10, &part(30.0, 7)), Change::Same);
        // another length at the same start, and a number that is none
        assert_eq!(placed.write(10, &part(30.0, 7)[..2]), Change::Unknown);
        assert_eq!(placed.write(10, &part(f32::NAN, 0)), Change::Unknown);
        assert_eq!(placed.write(10, &part(30.0, 0)), Change::Unknown, "forgotten after it");
    }
}
