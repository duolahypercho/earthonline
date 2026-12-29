//! Local visual perception for one observer, on the fixed simulation clock.
//! Supply nearby candidates and solid geometry in the same world coordinates.
//! A remembered position is evidence of a sighting, never a live track.

use crate::geom::P2;
use crate::social::{VISION_RANGE_M, in_vision_cone};
use std::collections::HashMap;

pub type Xyz = [f64; 3];

/// A solid footprint in XZ, extruded between absolute world heights.
/// Two points represent a wall. Longer rings may be open or closed.
#[derive(Clone, Debug, PartialEq)]
pub struct Occluder {
    pub id: u64,
    pub ring: Vec<P2>,
    pub y: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Entrance,
    Sign,
    Furnishing,
    Obstacle,
    Person,
    Target,
}

impl Kind {
    pub fn range_m(self) -> f64 {
        match self {
            Self::Entrance | Self::Person | Self::Target => VISION_RANGE_M,
            Self::Sign => 12.,
            Self::Obstacle => 9.,
            Self::Furnishing => 6.,
        }
    }
}

/// A point worth looking at, such as a face or the centre of a sign.
/// A shared ID exempts only that object's own geometry from the ray test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cue {
    pub id: u64,
    pub at: Xyz,
    pub kind: Kind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    New,
    Tracking,
    Returning,
    /// Ease away from the last visible point. The cue is no longer visible.
    Releasing,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attention {
    pub cue: Cue,
    pub weight: f32,
    pub reason: Reason,
}

fn distance_squared(a: Xyz, b: Xyz) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn side(a: P2, b: P2, p: P2) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// Clip the sightline to the solid's height *before* testing the footprint.
/// This also catches a ray entering through the top of a table, a vertical
/// ray inside a footprint and a sightline grazing a wall corner.
fn blocks(solid: &Occluder, eye: Xyz, at: Xyz) -> bool {
    let [y0, y1] = solid.y;
    let low = y0.min(y1);
    let high = y0.max(y1);
    if solid.ring.len() < 2
        || !y0.is_finite()
        || !y1.is_finite()
        || eye[1].max(at[1]) < low
        || eye[1].min(at[1]) > high
    {
        return false;
    }
    let dy = at[1] - eye[1];
    let (start, end) = if dy == 0. {
        (0., 1.)
    } else {
        let a = (low - eye[1]) / dy;
        let b = (high - eye[1]) / dy;
        (a.min(b).max(0.), a.max(b).min(1.))
    };
    let point = |t: f64| [eye[0] + t * (at[0] - eye[0]), eye[2] + t * (at[2] - eye[2])];
    let p = point(start);
    let q = point(end);
    let mut inside = false;
    let mut a = solid.ring[solid.ring.len() - 1];
    for &b in &solid.ring {
        // Inclusive bounds handle collinear walls and point-sized slices.
        if (0..2).all(|i| p[i].min(q[i]) <= a[i].max(b[i]) && a[i].min(b[i]) <= p[i].max(q[i]))
            && side(p, q, a) * side(p, q, b) <= 0.
            && side(a, b, p) * side(a, b, q) <= 0.
        {
            return true;
        }
        // With no boundary crossing, the clipped segment may be wholly
        // inside the solid. Even-odd containment works for either winding.
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < a[0] + (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1])
        {
            inside = !inside;
        }
        a = b;
    }
    inside
}

/// World-space eye and cue, yaw about +Y with forward [sin(yaw), cos(yaw)].
/// Use the social recognition cone on the ground plane and limit elevation
/// separately so a nearby sign or a low obstacle can still attract attention.
pub fn visible(eye: Xyz, yaw: f64, cue: Cue, occluders: &[Occluder]) -> bool {
    in_view(eye, yaw, cue) && !occluded(eye, cue, occluders)
}

fn in_view(eye: Xyz, yaw: f64, cue: Cue) -> bool {
    if !yaw.is_finite()
        || !eye.into_iter().all(f64::is_finite)
        || !cue.at.into_iter().all(f64::is_finite)
    {
        return false;
    }
    let distance = distance_squared(eye, cue.at);
    let dy = cue.at[1] - eye[1];
    // A 60 degree elevation limit, with a little extra room below for steps.
    let horizontal = (cue.at[0] - eye[0]).powi(2) + (cue.at[2] - eye[2]).powi(2);
    let vertical_limit = if dy < 0. { 7.5 } else { 3. };
    distance > 1e-8
        && distance <= cue.kind.range_m().powi(2)
        && dy * dy <= vertical_limit * horizontal
        && in_vision_cone([eye[0], eye[2]], yaw, [cue.at[0], cue.at[2]])
}

fn occluded(eye: Xyz, cue: Cue, occluders: &[Occluder]) -> bool {
    occluders
        .iter()
        .any(|o| o.id != cue.id && blocks(o, eye, cue.at))
}

type Cell = [i64; 2];
const CELL_M: f64 = 8.;
const MAX_CELLS: u64 = 256;

fn cell(p: P2) -> Cell {
    p.map(|v| (v / CELL_M).floor() as i64)
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: P2,
    hi: P2,
}

impl Bounds {
    fn ring(ring: &[P2]) -> Option<Self> {
        let mut lo = *ring.first()?;
        let mut hi = lo;
        for p in ring {
            for i in 0..2 {
                if !p[i].is_finite() {
                    return None;
                }
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        Some(Self { lo, hi })
    }

    fn ray(eye: Xyz, at: Xyz) -> Self {
        // Include the rounded t=1 endpoint used by the exact height clip.
        let end = |i: usize| eye[i] + (at[i] - eye[i]);
        Self {
            lo: [0, 2].map(|i| eye[i].min(at[i]).min(end(i))),
            hi: [0, 2].map(|i| eye[i].max(at[i]).max(end(i))),
        }
    }

    fn overlaps(self, other: Self) -> bool {
        (0..2).all(|i| self.lo[i] <= other.hi[i] && other.lo[i] <= self.hi[i])
    }

    fn cells(self) -> Option<impl Iterator<Item = Cell>> {
        let [x0, z0] = cell(self.lo);
        let [x1, z1] = cell(self.hi);
        let nx = x1.abs_diff(x0).checked_add(1)?;
        let nz = z1.abs_diff(z0).checked_add(1)?;
        if nx.checked_mul(nz)? > MAX_CELLS {
            return None;
        }
        Some((x0..=x1).flat_map(move |x| (z0..=z1).map(move |z| [x, z])))
    }
}

/// Shared, immutable broad phase. Build from the final static slices and
/// rebuild if their contents or order change. Dynamic door leaves belong in
/// the per-observation extra slice. No per-observer geometry is copied.
pub struct VisionIndex {
    cues: HashMap<Cell, Vec<usize>>,
    solids: HashMap<Cell, Vec<usize>>,
    bounds: Vec<Option<Bounds>>,
    wide: Vec<usize>,
    cue_count: usize,
}

impl VisionIndex {
    pub fn new(cues: &[Cue], occluders: &[Occluder]) -> Self {
        let mut index = Self {
            cues: HashMap::new(),
            solids: HashMap::new(),
            bounds: vec![None; occluders.len()],
            wide: Vec::new(),
            cue_count: cues.len(),
        };
        for (i, cue) in cues.iter().enumerate() {
            if cue.at.into_iter().all(f64::is_finite) {
                index
                    .cues
                    .entry(cell([cue.at[0], cue.at[2]]))
                    .or_default()
                    .push(i);
            }
        }
        // Multiple parts can share a fixture ID. Combine only identical
        // geometry, preserving gaps between separate parts of the fixture.
        let mut order: Vec<_> = (0..occluders.len()).collect();
        order.sort_unstable_by(|&i, &j| {
            let (a, b) = (&occluders[i], &occluders[j]);
            a.id.cmp(&b.id)
                .then_with(|| a.ring.len().cmp(&b.ring.len()))
                .then_with(|| a.y[0].total_cmp(&b.y[0]))
                .then_with(|| a.y[1].total_cmp(&b.y[1]))
                .then_with(|| {
                    a.ring
                        .iter()
                        .flatten()
                        .zip(b.ring.iter().flatten())
                        .map(|(x, z)| x.total_cmp(z))
                        .find(|c| !c.is_eq())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });
        order.dedup_by(|i, j| occluders[*i] == occluders[*j]);
        for i in order {
            let solid = &occluders[i];
            if solid.ring.len() < 2 || !solid.y.into_iter().all(f64::is_finite) {
                continue;
            }
            index.bounds[i] = Bounds::ring(&solid.ring);
            if let Some(cells) = index.bounds[i].and_then(Bounds::cells) {
                for key in cells {
                    index.solids.entry(key).or_default().push(i);
                }
            } else {
                // Very long shapes and malformed rings take the exact path
                // without allocating a grid spanning the entire district.
                index.wide.push(i);
            }
        }
        index
    }

    pub(super) fn blocked(&self, eye: Xyz, cue: Cue, occluders: &[Occluder]) -> bool {
        let ray = Bounds::ray(eye, cue.at);
        let Some(cells) = ray.cells() else {
            return occluded(eye, cue, occluders);
        };
        let hits = |i: usize| {
            let solid = &occluders[i];
            solid.id != cue.id && blocks(solid, eye, cue.at)
        };
        for key in cells {
            let Some(indices) = self.solids.get(&key) else {
                continue;
            };
            for &i in indices {
                let b = self.bounds[i].unwrap();
                // Test a multi-cell solid once, in the first cell shared by
                // the two boxes. No scratch allocation or per-ray sort.
                if b.overlaps(ray)
                    && key == cell([b.lo[0].max(ray.lo[0]), b.lo[1].max(ray.lo[1])])
                    && hits(i)
                {
                    return true;
                }
            }
        }
        self.wide
            .iter()
            .any(|&i| self.bounds[i].is_none_or(|b| b.overlaps(ray)) && hits(i))
    }
}

const MEMORY_LIMIT: usize = 64;
const DWELL_S: f64 = 0.45;
const ATTACK_S: f64 = 0.12;
const RELEASE_S: f64 = 0.22;

fn salience(eye: Xyz, cue: Cue) -> f64 {
    let distance = distance_squared(eye, cue.at).sqrt();
    let priority = match cue.kind {
        Kind::Obstacle if distance <= 2. => return 5.,
        Kind::Target => 3.,
        Kind::Obstacle => 2.4,
        Kind::Person => 2.,
        Kind::Entrance => 1.6,
        Kind::Sign => 1.4,
        Kind::Furnishing => 1.,
    };
    priority * (1. - 0.4 * distance / cue.kind.range_m())
}

/// State belongs to a single observer. Reuse it across ticks and reset it
/// when changing residents. The input slices need only cover the local area.
#[derive(Clone, Debug, Default)]
pub struct Perception {
    visible: Vec<Cue>,
    seen: Vec<Cue>,
    // Last observation tick, indexed alongside the ID-sorted memory.
    stamps: Vec<u64>,
    tick: u64,
    focus: Option<Attention>,
    dwell: f64,
}

impl Perception {
    /// The current frame's unobstructed cues, sorted by stable ID.
    pub fn visible(&self) -> &[Cue] {
        &self.visible
    }

    /// Up to 64 last-known positions, sorted by ID, including current sights.
    pub fn seen(&self) -> &[Cue] {
        &self.seen
    }

    pub fn remembered(&self, id: u64) -> Option<Cue> {
        self.seen
            .binary_search_by_key(&id, |c| c.id)
            .ok()
            .map(|i| self.seen[i])
    }

    fn remember(&mut self, cue: Cue) {
        let mut index = match self.seen.binary_search_by_key(&cue.id, |c| c.id) {
            Ok(i) => {
                self.seen[i] = cue;
                self.stamps[i] = self.tick;
                return;
            }
            Err(i) => i,
        };
        if self.seen.len() == MEMORY_LIMIT {
            // Oldest observation first, breaking ties by the highest ID.
            let oldest = (0..MEMORY_LIMIT)
                .rev()
                .min_by_key(|&i| self.stamps[i])
                .unwrap();
            if self.stamps[oldest] == self.tick && index == MEMORY_LIMIT {
                return;
            }
            self.seen.remove(oldest);
            self.stamps.remove(oldest);
            if oldest < index {
                index -= 1;
            }
        }
        self.seen.insert(index, cue);
        self.stamps.insert(index, self.tick);
    }

    /// Advance once per simulation tick. Feed the returned point and weight
    /// to the gaze controller. Only visible candidates may update memory.
    pub fn observe(
        &mut self,
        eye: Xyz,
        yaw: f64,
        dt: f64,
        cues: &[Cue],
        occluders: &[Occluder],
    ) -> Option<Attention> {
        self.visible.clear();
        self.visible.extend(
            cues.iter()
                .copied()
                .filter(|&cue| visible(eye, yaw, cue, occluders)),
        );
        self.finish(eye, dt)
    }

    /// Same perception and memory update as observe(), with static broad
    /// phase and an uncached set of moving occluders for this observation.
    pub fn observe_indexed(
        &mut self,
        eye: Xyz,
        yaw: f64,
        dt: f64,
        index: &VisionIndex,
        cues: &[Cue],
        occluders: &[Occluder],
        extra: &[Occluder],
    ) -> Option<Attention> {
        self.visible.clear();
        if !eye.into_iter().all(f64::is_finite) || !yaw.is_finite() {
            return self.finish(eye, dt);
        }
        let nearby = Bounds {
            lo: [eye[0] - VISION_RANGE_M, eye[2] - VISION_RANGE_M],
            hi: [eye[0] + VISION_RANGE_M, eye[2] + VISION_RANGE_M],
        };
        if let Some(cells) = nearby.cells()
            && index.cue_count == cues.len()
            && index.bounds.len() == occluders.len()
        {
            for key in cells {
                let Some(indices) = index.cues.get(&key) else {
                    continue;
                };
                for &i in indices {
                    let cue = cues[i];
                    if in_view(eye, yaw, cue)
                        && !occluded(eye, cue, extra)
                        && !index.blocked(eye, cue, occluders)
                    {
                        self.visible.push(cue);
                    }
                }
            }
        } else {
            self.visible.extend(
                cues.iter()
                    .copied()
                    .filter(|&cue| visible(eye, yaw, cue, occluders) && !occluded(eye, cue, extra)),
            );
        }
        self.finish(eye, dt)
    }

    fn finish(&mut self, eye: Xyz, dt: f64) -> Option<Attention> {
        let dt = if dt.is_finite() { dt.max(0.) } else { 0. };
        self.tick += 1;
        // Duplicate samples for one object resolve to the nearest point.
        // Stable geometric tie-breaks keep input enumeration order irrelevant.
        self.visible.sort_unstable_by(|a, b| {
            a.id.cmp(&b.id)
                .then_with(|| distance_squared(eye, a.at).total_cmp(&distance_squared(eye, b.at)))
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.at[0].total_cmp(&b.at[0]))
                .then_with(|| a.at[1].total_cmp(&b.at[1]))
                .then_with(|| a.at[2].total_cmp(&b.at[2]))
        });
        self.visible.dedup_by_key(|cue| cue.id);

        let mut best = None;
        let mut current = None;
        for &cue in &self.visible {
            let score = salience(eye, cue);
            if best.is_none_or(|(_, old)| score > old) {
                best = Some((cue, score));
            }
            if self.focus.is_some_and(|f| f.cue.id == cue.id) {
                current = Some((cue, score));
            }
        }
        let chosen = best.map(|(winner, score)| {
            // Keep a fixation through small changes in distance. A nearby
            // obstacle can interrupt even during the initial dwell.
            if let Some((cue, old)) = current
                && (score <= old * 1.15 || (self.dwell < DWELL_S && score < 5.))
            {
                cue
            } else {
                winner
            }
        });
        self.focus = if let Some(cue) = chosen {
            let previous = self.focus.filter(|f| f.cue.id == cue.id);
            let tracking = previous.is_some_and(|f| f.reason != Reason::Releasing);
            let reason = if tracking {
                Reason::Tracking
            } else if self.remembered(cue.id).is_some() {
                Reason::Returning
            } else {
                Reason::New
            };
            self.dwell = if tracking { self.dwell + dt } else { dt };
            let weight = previous.map_or(0., |f| f.weight) + (dt / ATTACK_S) as f32;
            Some(Attention {
                cue,
                reason,
                weight: weight.min(1.),
            })
        } else {
            self.dwell = 0.;
            self.focus.and_then(|mut last| {
                last.reason = Reason::Releasing;
                last.weight -= (dt / RELEASE_S) as f32;
                (last.weight > 0.).then_some(last)
            })
        };
        for i in 0..self.visible.len() {
            self.remember(self.visible[i]);
        }
        self.focus
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EYE: Xyz = [0., 1.6, 0.];

    fn person(id: u64, x: f64, z: f64) -> Cue {
        Cue {
            id,
            at: [x, 1.6, z],
            kind: Kind::Person,
        }
    }

    fn wall() -> Occluder {
        Occluder {
            id: 9,
            ring: vec![[-1., 2.], [1., 2.]],
            y: [0., 2.5],
        }
    }

    #[test]
    fn indexed_matches_brute_across_turns_boundaries_and_memory_eviction() {
        let mut cues: Vec<_> = (0..120)
            .map(|i| {
                let x = f64::from(i % 12) * 1.5 - 8.;
                let z = f64::from(i / 12) * 1.8 - 8.;
                person(u64::from(i as u32), x, z)
            })
            .collect();
        // One identity with two equally distant candidates. The stable
        // tie-break and the own-geometry exemption must survive indexing.
        cues.extend([person(300, -1., 4.), person(300, 1., 4.), person(9, 0., 4.)]);
        cues.push(person(1000, f64::NAN, 0.));
        let mut solids = vec![
            wall(),
            wall(),
            Occluder {
                id: 9,
                ring: vec![[3., -2.], [3., 4.]],
                y: [1., 3.],
            },
        ];
        solids.extend((0..60).map(|i| Occluder {
            id: i + 500,
            ring: vec![[i as f64 + 100., 1.], [i as f64 + 100., 2.]],
            y: [0., 3.],
        }));
        let index = VisionIndex::new(&cues, &solids);
        let mut brute = Perception::default();
        let mut fast = Perception::default();
        for tick in 0..480 {
            let yaw = f64::from(tick) * 0.47;
            let eye = [yaw.sin() * 8., 1.6 + 0.2 * yaw.cos(), yaw.cos() * 8.];
            let dt = 1. / 60.;
            let expected = brute.observe(eye, yaw, dt, &cues, &solids);
            let actual = fast.observe_indexed(eye, yaw, dt, &index, &cues, &solids, &[]);
            assert_eq!(actual, expected, "tick {tick}");
            assert_eq!(fast.visible(), brute.visible(), "visible at {tick}");
            assert_eq!(fast.seen(), brute.seen(), "memory at {tick}");
            assert_eq!(fast.stamps, brute.stamps);
            assert_eq!(fast.dwell.to_bits(), brute.dwell.to_bits());
        }
    }

    #[test]
    fn long_wall_and_dynamic_leaf_are_never_dropped() {
        let cues = [person(1, 0., 4.), person(2, 0., 1.)];
        let long = Occluder {
            id: 9,
            ring: vec![[-1e8, 2.], [1e8, 2.]],
            y: [0., 3.],
        };
        let solids = [long.clone(), long];
        let index = VisionIndex::new(&cues, &solids);
        assert_eq!(index.wide.len(), 1);
        let mut p = Perception::default();
        let first = p
            .observe_indexed(EYE, 0., 0.15, &index, &cues, &solids, &[])
            .unwrap();
        assert_eq!(first.cue, cues[1]);
        assert_eq!(p.visible(), &[cues[1]]);
        let mut leaf = wall();
        leaf.ring = vec![[-0.8, 0.5], [0.8, 0.5]];
        let hidden = p
            .observe_indexed(EYE, 0., 0.05, &index, &cues, &solids, &[leaf.clone()])
            .unwrap();
        assert_eq!(hidden.reason, Reason::Releasing);
        assert!(p.visible().is_empty());
        leaf.ring = vec![[0.8, 0.5], [0.8, 1.5]];
        let open = p
            .observe_indexed(EYE, 0., 0.05, &index, &cues, &solids, &[leaf])
            .unwrap();
        assert_eq!(open.reason, Reason::Returning);
        assert_eq!(p.visible(), &[cues[1]]);
    }

    #[test]
    fn invalid_and_partial_rings_and_exact_range_match_the_full_scan() {
        let cues = [person(1, 0., 15.), person(2, -0.5, 3.), person(8, 0., 5.)];
        let solids = [
            Occluder {
                id: 8,
                ring: vec![[-1., 2.], [1., 2.], [f64::NAN, 2.]],
                y: [0., 3.],
            },
            Occluder {
                id: 1,
                ring: vec![],
                y: [0., 3.],
            },
            Occluder {
                id: 2,
                ring: vec![[0., 1.], [1., 1.]],
                y: [0., f64::NAN],
            },
        ];
        let index = VisionIndex::new(&cues, &solids);
        let mut brute = Perception::default();
        let mut fast = Perception::default();
        for (eye, yaw, dt) in [
            (EYE, 0., 0.12),
            ([f64::INFINITY, 1.6, 0.], 0., 0.05),
            (EYE, f64::NAN, 0.05),
            (EYE, 0., f64::NAN),
        ] {
            assert_eq!(
                fast.observe_indexed(eye, yaw, dt, &index, &cues, &solids, &[]),
                brute.observe(eye, yaw, dt, &cues, &solids)
            );
            assert_eq!(fast.visible(), brute.visible());
            assert_eq!(fast.seen(), brute.seen());
        }
    }

    #[test]
    fn cone_range_and_height_use_world_axes() {
        let front = person(1, 0., 3.);
        assert!(visible(EYE, 0., front, &[]));
        assert!(!visible(EYE, 0., person(1, 0., -3.), &[]));
        assert!(!visible(EYE, 0., person(1, 3., 0.), &[]));
        assert!(visible(
            EYE,
            std::f64::consts::FRAC_PI_2,
            person(1, 3., 0.),
            &[]
        ));
        assert!(visible(EYE, 0., person(1, 0., 15.), &[]));
        assert!(!visible(EYE, 0., person(1, 0., 15.1), &[]));
        let seat = Cue {
            kind: Kind::Furnishing,
            ..front
        };
        assert!(visible(EYE, 0., seat, &[]));
        assert!(!visible(
            EYE,
            0.,
            Cue {
                at: [0., 1.6, 7.],
                ..seat
            },
            &[]
        ));
        assert!(visible(
            EYE,
            0.,
            Cue {
                at: [0., 3., 2.],
                ..front
            },
            &[]
        ));
        assert!(!visible(
            EYE,
            0.,
            Cue {
                at: [0., 8., 1.],
                ..front
            },
            &[]
        ));
        assert!(!visible(
            EYE,
            0.,
            Cue {
                at: [0., f64::NAN, 1.],
                ..front
            },
            &[]
        ));
        assert!(!visible(EYE, f64::NAN, front, &[]));
    }

    #[test]
    fn wall_and_low_furniture_block_only_the_intersected_height() {
        let face = person(1, 0., 4.);
        let mut barrier = wall();
        assert!(!visible(EYE, 0., face, std::slice::from_ref(&barrier)));
        assert!(visible(
            EYE,
            0.,
            person(9, 0., 4.),
            std::slice::from_ref(&barrier)
        ));
        assert!(visible(
            EYE,
            0.,
            person(1, 0., 1.),
            std::slice::from_ref(&barrier)
        ));
        assert!(!visible(
            EYE,
            0.,
            person(1, 2., 4.),
            std::slice::from_ref(&barrier)
        ));
        assert!(visible(
            EYE,
            0.,
            person(1, 2.01, 4.),
            std::slice::from_ref(&barrier)
        ));
        barrier.y = [0., 1.];
        assert!(visible(EYE, 0., face, std::slice::from_ref(&barrier)));
        assert!(!visible(
            EYE,
            0.,
            Cue {
                at: [0., 0.2, 4.],
                ..face
            },
            &[barrier]
        ));
    }

    #[test]
    fn a_ray_can_enter_the_top_of_a_solid_between_its_edges() {
        let mut solid = Occluder {
            id: 9,
            ring: vec![[-1., 1.], [1., 1.], [1., 3.], [-1., 3.]],
            y: [0., 1.],
        };
        let target = Cue {
            at: [0., 0.4, 2.5],
            ..person(1, 0., 2.5)
        };
        assert!(!visible(EYE, 0., target, std::slice::from_ref(&solid)));
        solid.ring.reverse();
        solid.ring.push(solid.ring[0]);
        assert!(!visible(EYE, 0., target, std::slice::from_ref(&solid)));
        assert!(visible(EYE, 0., person(1, 0., 2.5), &[solid]));
    }

    #[test]
    fn occlusion_releases_attention_without_tracking_the_hidden_person() {
        let mut p = Perception::default();
        let first = person(1, 0., 1.);
        let hidden = person(1, 0., 4.);
        let attention = p.observe(EYE, 0., 0.15, &[first], &[wall()]).unwrap();
        assert_eq!(attention.reason, Reason::New);
        assert_eq!(attention.weight, 1.);
        let release = p.observe(EYE, 0., 0.05, &[hidden], &[wall()]).unwrap();
        assert_eq!(release.reason, Reason::Releasing);
        assert_eq!(release.cue, first);
        assert!(release.weight > 0. && release.weight < attention.weight);
        assert!(p.visible().is_empty());
        assert_eq!(p.remembered(1), Some(first));
        assert!(p.observe(EYE, 0., 0.25, &[hidden], &[wall()]).is_none());
        assert_eq!(p.seen(), &[first]);
        let next = p.observe(EYE, 0., 0.05, &[hidden], &[]).unwrap();
        assert_eq!(next.reason, Reason::Returning);
        assert_eq!(p.remembered(1), Some(hidden));
    }

    #[test]
    fn stable_dwell_and_obstacle_priority_ignore_input_order() {
        let mut a = Perception::default();
        let mut b = Perception::default();
        let pair = [person(3, 0., 5.), person(2, 0., 5.)];
        let out = a.observe(EYE, 0., 0.05, &pair, &[]).unwrap();
        assert_eq!(out.cue.id, 2);
        assert_eq!(
            b.observe(EYE, 0., 0.05, &[pair[1], pair[0]], &[]),
            Some(out)
        );
        let target = Cue {
            kind: Kind::Target,
            ..pair[0]
        };
        let held = a.observe(EYE, 0., 0.05, &[target, pair[1]], &[]).unwrap();
        assert_eq!(held.reason, Reason::Tracking);
        assert_eq!(held.cue.id, 2);
        assert!(held.weight > out.weight);
        let obstacle = Cue {
            kind: Kind::Obstacle,
            ..person(4, 0., 1.5)
        };
        assert_eq!(
            a.observe(EYE, 0., 0.05, &[target, pair[1], obstacle], &[])
                .unwrap()
                .cue,
            obstacle
        );
    }

    #[test]
    fn sparse_memory_is_bounded_and_recent_sightings_survive_eviction() {
        let mut p = Perception::default();
        for id in 0..MEMORY_LIMIT as u64 {
            p.observe(EYE, 0., 1. / 60., &[person(id, 0., 3.)], &[]);
        }
        let renewed = person(0, 0., 2.);
        p.observe(EYE, 0., 1. / 60., &[renewed, person(100, 0., 2.)], &[]);
        assert_eq!(p.seen().len(), MEMORY_LIMIT);
        assert_eq!(p.remembered(0), Some(renewed));
        assert!(p.remembered(1).is_none());
        assert!(p.seen().windows(2).all(|pair| pair[0].id < pair[1].id));
    }
}
