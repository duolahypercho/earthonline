//! Ground plants inside outlines and along lines given as data (`--planted-areas`,
//! opt-in): a yard, a verge, a roof bed, a joint between slabs, a row of planters
//! indoors. A `Planting` says where, which species of the table and how much of the
//! ground they cover; nothing here knows what kind of place it is.
//!
//! Cover is the published random-overlap law for plants placed independently: plants of
//! mean area `a` at `n` per square metre leave exp(-n a) of the ground open. `a` is
//! measured from the grown meshes (`projected_area`), so a planting covers what it asks for.
//!
//! What stands in a planting depends only on its own id, shape and numbers: another
//! planting beside it, or the order cells are cooked in, moves nothing. A `bare` planting
//! wins over every other plant, the street's own included; any other planting replaces the
//! street's plants inside it.

use super::placement::{clump, crack_grad_at, grad_at, projected_area};
use super::rng::{Rng, hash_pos, hash_str, unit};
use super::species::{Form, index, table};
use super::{GroundPlant, Site, jitter};
use crate::PropsWorld;
use crate::roadway::{P2, Ring, seg_distance};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{OnceLock, RwLock};

/// One planted (or kept bare) piece of ground, world metres.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Planting {
    /// Unique in its source. It seeds the planting.
    pub id: String,
    /// Its edge as [x, z] corners, closed by itself. Give this or `line`.
    #[serde(default)]
    pub outline: Vec<P2>,
    /// The middle of a strip `width_m` wide, as [x, z] points.
    #[serde(default)]
    pub line: Vec<P2>,
    #[serde(default)]
    pub width_m: f64,
    /// Nothing grows here and nothing leans in. Takes no plants.
    #[serde(default)]
    pub bare: bool,
    /// [species id of the table, its part of the planted cover]; the parts need not add to 1.
    #[serde(default)]
    pub plants: Vec<(String, f64)>,
    /// The part of the ground under leaves seen from above (of the line's length, for a line).
    #[serde(default)]
    pub cover: f64,
    /// The plants' heights (m), inside each species' own range. None: that range.
    #[serde(default)]
    pub height_m: Option<[f32; 2]>,
    /// The size of thick and thin patches (m). None: even.
    #[serde(default)]
    pub patch_m: Option<f64>,
    /// The height it stands at (a roof, a floor). None: the drawn ground.
    #[serde(default)]
    pub level_m: Option<f64>,
}

/// A JSON list of plantings.
pub fn from_json(text: &str) -> Result<Vec<Planting>> {
    serde_json::from_str(text).context("plantings")
}

/// Replace every planting of `source` (a building plan, a park, an editor); an empty list
/// removes them. Refused as a whole when one of them cannot be planted. The cells are
/// planted again on the next frame.
pub fn set(source: &str, plantings: Vec<Planting>) -> Result<()> {
    STORE.write().unwrap().set(source, plantings)
}

/// Counts the changes made by `set`.
pub fn revision() -> u32 {
    STORE.read().unwrap().revision
}

/// Whether `set` would take `plantings`; nothing changes.
pub fn check(plantings: &[Planting]) -> Result<()> {
    Store::default().set("check", plantings.to_vec())
}

/// Whether a planting that reaches into `cell` ([x0, z0, x1, z1]) was added, changed or removed
/// after revision `since`. Past the changes kept, everything was.
pub fn changed_since(since: u32, cell: [f64; 4]) -> bool {
    STORE.read().unwrap().changed_since(since, cell)
}

/// Add the plantings' plants whose foot is in `cell` ([x0, z0, x1, z1]) to the street's.
pub(crate) fn plant(w: &PropsWorld, cell: [f64; 4], out: &mut Vec<GroundPlant>) {
    let ground = |x: f64, z: f64, along: Option<P2>| {
        let grad = along.map_or_else(|| grad_at(w, x, z), |t| crack_grad_at(w, x, z, t[0], t[1]));
        (w.ground(x, z), grad)
    };
    STORE.read().unwrap().plant(&ground, &w.ground_openings, cell, out);
}

static STORE: RwLock<Store> = RwLock::new(Store { sources: BTreeMap::new(), revision: 0, changes: VecDeque::new(), forgotten: 0 });

/// The changed boxes kept, and how far a planting's plants reach past its box (m).
const CHANGES: usize = 1024;
const LEAN_M: f64 = 4.0;

/// The squares a planting is sown by (m; divides the props' 32 m fine cell).
const SQUARE_M: f64 = 0.5;
/// The most plants one planting may put in a 32 m cell: a sixteenth of the props'
/// instances (eo-render `INSTANCE_CAPACITY`), which the whole view shares.
pub const MAX_PER_CELL: f64 = 8192.0;
/// A plant is never drawn larger than this times its own grown size.
const GROW_MAX: f32 = 1.5;

#[derive(Default)]
struct Store {
    sources: BTreeMap<String, Vec<Area>>,
    revision: u32,
    /// (revision, box) of each planting that came, went or changed.
    changes: VecDeque<(u32, [f64; 4])>,
    /// The newest revision whose boxes are no longer kept.
    forgotten: u32,
}

struct Area {
    spec: Planting,
    salt: u32,
    /// The outline (none for a line).
    ring: Option<Ring>,
    /// [x0, z0, x1, z1]
    bounds: [f64; 4],
    /// Species and plants per square metre (per metre of a line).
    sown: Vec<(usize, f64)>,
}

/// A plant as drawn before it has a foot.
struct Drawn {
    forms: [u8; 2],
    yaw: f32,
    scale: [f32; 3],
    lean: f32,
    tint: [f32; 3],
    seed: u32,
}

/// Each variant's height (m) and the ground it covers (m2), grown once.
fn sizes(id: usize) -> &'static [(f32, f64)] {
    static S: OnceLock<Vec<OnceLock<Vec<(f32, f64)>>>> = OnceLock::new();
    let s = S.get_or_init(|| table().iter().map(|_| OnceLock::new()).collect());
    s[id].get_or_init(|| {
        let sp = &table()[id];
        (0..sp.variants)
            .map(|v| {
                let m = super::grow(sp, v, 0);
                (m.v.iter().map(|p| p.pos[1]).fold(0.0, f32::max), projected_area(&m))
            })
            .collect()
    })
}

/// The plant of species `id` that stands at (x, z) in a planting salted `salt`.
fn draw(id: usize, height: Option<[f32; 2]>, salt: u32, x: f64, z: f64) -> Drawn {
    let sp = &table()[id];
    let (seed, yaw, s, lean, tint) = jitter(sp, x, z);
    let own = hash_pos(x, z, salt ^ seed);
    let sizes = sizes(id);
    let target = height.map(|[a, b]| {
        let (a, b) = (a.max(sp.height_m[0]), b.min(sp.height_m[1]));
        a + (b - a) * unit(own.rotate_left(7))
    });
    // (one of the three grown forms nearest the height asked for)
    let pick = |from: u32, to: u32| {
        let mut forms: Vec<u32> = (from..to).collect();
        if let Some(t) = target {
            let off = |v: u32| (sizes[v as usize].0 - t).abs();
            forms.sort_by(|&a, &b| off(a).total_cmp(&off(b)));
            forms.truncate(3);
        }
        forms[own as usize % forms.len()] as u8
    };
    let pool = sp.bloom_pool();
    let leafy = pick(pool, sp.variants);
    let forms = [if pool > 0 { pick(0, pool) } else { leafy }, leafy];
    let scale = match target {
        None => s,
        Some(t) => {
            let top = forms.map(|v| sizes[v as usize].0).into_iter().fold(0.0, f32::max);
            let k = (t / top).min(GROW_MAX);
            [k * s[0] / s[1], k, k * s[2] / s[1]]
        }
    };
    Drawn { forms, yaw, scale, lean, tint, seed }
}

impl Area {
    fn new(spec: Planting) -> Result<Self> {
        let finite = spec.outline.iter().chain(&spec.line).flatten().all(|v| v.is_finite());
        ensure!(finite && spec.level_m.is_none_or(f64::is_finite), "its numbers must be finite");
        ensure!(spec.outline.is_empty() != spec.line.is_empty(), "give an outline or a line, one of the two");
        let of_line = !spec.line.is_empty();
        let half = 0.5 * spec.width_m;
        let extent = if of_line {
            ensure!(spec.line.len() >= 2 && length(&spec.line) > 0.0, "a line needs two points apart");
            ensure!(half > 0.0 && half.is_finite(), "a line needs its width_m");
            length(&spec.line)
        } else {
            ensure!(spec.outline.len() >= 3 && spec.width_m == 0.0, "an outline needs three corners and takes no width_m");
            let a = area(&spec.outline);
            ensure!(a > 1e-4, "its outline holds no ground");
            a
        };
        let points = if of_line { &spec.line } else { &spec.outline };
        let bounds = points.iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| {
            [b[0].min(p[0] - half), b[1].min(p[1] - half), b[2].max(p[0] + half), b[3].max(p[1] + half)]
        });
        let salt = hash_str(&spec.id);
        let mut sown = vec![];
        if spec.bare {
            ensure!(spec.plants.is_empty() && spec.cover == 0.0, "a bare planting takes no plants and no cover");
        } else {
            ensure!(!spec.plants.is_empty(), "name its plants, or make it bare");
            ensure!(spec.cover > 0.0 && spec.cover <= 0.95, "cover must be over 0 and at most 0.95");
            ensure!(spec.patch_m.is_none_or(|p| p > 0.0 && p.is_finite()), "patch_m must be over 0");
            ensure!(spec.height_m.is_none_or(|[a, b]| a > 0.0 && a <= b), "height_m is [least, most] in metres");
            ensure!(spec.plants.iter().all(|p| p.1 > 0.0 && p.1.is_finite()), "each plant's part must be over 0");
            let parts: f64 = spec.plants.iter().map(|p| p.1).sum();
            for (name, part) in &spec.plants {
                let Some(id) = index(name) else {
                    let known: Vec<&str> = table().iter().map(|s| s.id.as_str()).collect();
                    bail!("no ground plant {name}; the table holds {}", known.join(", "));
                };
                let sp = &table()[id];
                ensure!(sp.form != Form::Vine, "{name} climbs a wall, it cannot cover ground");
                if let Some([a, b]) = spec.height_m {
                    let [lo, hi] = sp.height_m;
                    ensure!(a <= hi && b >= lo, "{name} grows {lo} to {hi} m tall, not {a} to {b}");
                }
                // the mean ground of one plant of it, over the plants it would draw
                let n = 64;
                let mean = (0..n)
                    .map(|k| {
                        let d = draw(id, spec.height_m, salt, f64::from(k), 0.5);
                        sizes(id)[d.forms[1] as usize].1 * f64::from(d.scale[0] * d.scale[2])
                    })
                    .sum::<f64>()
                    / f64::from(n);
                // (a line counts how much of its length they cover)
                let one = if of_line { 2.0 * (mean / std::f64::consts::PI).sqrt() } else { mean };
                ensure!(one > 0.0, "{name} covers no ground");
                sown.push((id, -(1.0 - spec.cover).ln() * part / parts / one));
            }
            let cell = if of_line { extent.min(64.0) } else { extent.min(1024.0) };
            let plants = sown.iter().map(|s| s.1).sum::<f64>() * cell;
            ensure!(plants <= MAX_PER_CELL, "it needs {plants:.0} plants in one 32 m cell, over {MAX_PER_CELL}: lower its cover, or use larger plants");
        }
        let ring = (!of_line).then(|| Ring::new(spec.outline.clone(), 0));
        Ok(Self { salt, ring, bounds, sown, spec })
    }

    /// Whether anything within `r` of (x, z) is on it.
    fn touches(&self, x: f64, z: f64, r: f64) -> bool {
        match &self.ring {
            Some(ring) => ring.touches(x, z, r),
            None => self.spec.line.windows(2).any(|s| seg_distance(x, z, s[0], s[1]) < 0.5 * self.spec.width_m + r),
        }
    }

    /// Its plants' feet in `cell`: species, x, z and, on a line, the line's direction.
    fn feet(&self, cell: [f64; 4], put: &mut dyn FnMut(usize, f64, f64, Option<P2>)) {
        let b = self.bounds;
        let (x0, z0, x1, z1) = (cell[0].max(b[0]), cell[1].max(b[1]), cell[2].min(b[2]), cell[3].min(b[3]));
        if x0 >= x1 || z0 >= z1 {
            return;
        }
        let rng = |i: i64, j: i64, k: usize| {
            let salt = self.salt.wrapping_add((k as u32).wrapping_mul(0x9e37_79b9));
            Rng::new(u64::from(hash_pos(i as f64, j as f64, salt)) << 32 | u64::from(salt))
        };
        let inside = |x: f64, z: f64| x >= cell[0] && x < cell[2] && z >= cell[1] && z < cell[3];
        let thick = |x: f64, z: f64| self.spec.patch_m.map_or(1.0, |p| 2.0 * clump(x, z, p));
        let squares = |a: f64, b: f64| (a / SQUARE_M).floor() as i64..(b / SQUARE_M).ceil() as i64;
        if let Some(ring) = &self.ring {
            for i in squares(x0, x1) {
                for j in squares(z0, z1) {
                    let mid = [(i as f64 + 0.5) * SQUARE_M, (j as f64 + 0.5) * SQUARE_M];
                    for (k, &(id, rate)) in self.sown.iter().enumerate() {
                        let mut r = rng(i, j, k);
                        let n = (rate * SQUARE_M * SQUARE_M * thick(mid[0], mid[1]) + f64::from(r.f())) as u32;
                        for _ in 0..n {
                            let x = (i as f64 + f64::from(r.f())) * SQUARE_M;
                            let z = (j as f64 + f64::from(r.f())) * SQUARE_M;
                            if inside(x, z) && ring.touches(x, z, 0.0) {
                                put(id, x, z, None);
                            }
                        }
                    }
                }
            }
            return;
        }
        let total = length(&self.spec.line);
        for i in squares(0.0, total) {
            for (k, &(id, rate)) in self.sown.iter().enumerate() {
                let mut r = rng(i, 0, k);
                let mid = along(&self.spec.line, ((i as f64 + 0.5) * SQUARE_M).min(total)).0;
                let n = (rate * SQUARE_M * thick(mid[0], mid[1]) + f64::from(r.f())) as u32;
                for _ in 0..n {
                    let s = (i as f64 + f64::from(r.f())) * SQUARE_M;
                    let across = (f64::from(r.f()) - 0.5) * self.spec.width_m;
                    if s > total {
                        continue;
                    }
                    let (p, t) = along(&self.spec.line, s);
                    let (x, z) = (p[0] - t[1] * across, p[1] + t[0] * across);
                    if inside(x, z) {
                        put(id, x, z, Some(t));
                    }
                }
            }
        }
    }
}

/// The height kept clear over bare ground (m): 80 inches, the least headroom over a walk
/// (2010 ADA Standards for Accessible Design, 307.4).
const HEADROOM_M: f64 = 2.032;

impl Area {
    /// Whether a plant with its foot in this planting's outline meets the planting, whose
    /// surface is at `y`: it reaches up to the surface, and its foot is no higher than what
    /// grows there (over bare ground, than the headroom).
    fn meets(&self, p: &GroundPlant, y: f64) -> bool {
        let tall = match self.spec.height_m {
            _ if self.spec.bare => HEADROOM_M,
            Some(h) => f64::from(h[1]),
            None => self.sown.iter().map(|s| f64::from(table()[s.0].height_m[1])).fold(0.0, f64::max),
        };
        let top = p.pos[1] + f64::from(table()[p.species as usize].height_m[1] * p.scale[1]);
        top >= y && p.pos[1] <= y + tall
    }
}

impl Store {
    fn set(&mut self, source: &str, plantings: Vec<Planting>) -> Result<()> {
        let mut seen = std::collections::BTreeSet::new();
        let mut areas = vec![];
        for p in plantings {
            let id = p.id.clone();
            ensure!(!id.is_empty() && seen.insert(id.clone()), "{source}: planting ids must be given and differ ({id:?})");
            areas.push(Area::new(p).with_context(|| format!("{source}: planting {id}"))?);
        }
        let old = self.sources.remove(source).unwrap_or_default();
        self.revision = self.revision.wrapping_add(1);
        let only = |a: &[Area], b: &[Area]| a.iter().filter(|a| !b.iter().any(|b| b.spec == a.spec)).map(|a| a.bounds).collect::<Vec<_>>();
        for bounds in only(&old, &areas).into_iter().chain(only(&areas, &old)) {
            self.changes.push_back((self.revision, bounds));
        }
        while self.changes.len() > CHANGES {
            self.forgotten = self.changes.pop_front().map_or(0, |c| c.0);
        }
        if !areas.is_empty() {
            self.sources.insert(source.to_owned(), areas);
        }
        Ok(())
    }

    fn changed_since(&self, since: u32, cell: [f64; 4]) -> bool {
        since < self.forgotten || self.changes.iter().rev().take_while(|c| c.0 > since).any(|(_, b)| overlaps(*b, cell))
    }

    fn plant(&self, ground: &dyn Fn(f64, f64, Option<P2>) -> (f64, [f32; 2]), openings: &[Ring], cell: [f64; 4], out: &mut Vec<GroundPlant>) {
        // (the widest a plant leans into the cell from beside it)
        let near = |a: &&Area| overlaps(a.bounds, cell);
        let areas: Vec<&Area> = self.sources.values().flatten().filter(near).collect();
        if areas.is_empty() {
            return;
        }
        // (the street's plants stand on the ground, as a planting with no level does)
        out.retain(|p| {
            let [x, _, z] = p.pos;
            !areas.iter().any(|a| a.touches(x, z, if a.spec.bare { reach(p) } else { 0.0 }) && a.spec.level_m.is_none_or(|y| a.meets(p, y)))
        });
        for a in &areas {
            a.feet(cell, &mut |id, x, z, line| {
                let d = draw(id, a.spec.height_m, a.salt, x, z);
                let mut p = GroundPlant {
                    species: id as u16,
                    site: Site::Area(d.forms),
                    pos: [x, 0.0, z],
                    yaw: d.yaw,
                    scale: d.scale,
                    lean: d.lean,
                    tint: d.tint,
                    grad: [0.0; 2],
                    seed: d.seed,
                };
                let r = reach(&p);
                match a.spec.level_m {
                    Some(y) => p.pos[1] = y,
                    None if openings.iter().any(|o| o.touches(x, z, r)) => return,
                    None => (p.pos[1], p.grad) = ground(x, z, line),
                }
                let over = |b: &Area| match (a.spec.level_m, b.spec.level_m) {
                    (None, None) => true,
                    (_, level) => b.meets(&p, level.unwrap_or_else(|| ground(x, z, None).0)),
                };
                if areas.iter().any(|b| b.spec.bare && b.touches(x, z, r) && over(b)) {
                    return;
                }
                out.push(p);
            });
        }
    }
}

/// Whether a planting's box can reach into `cell`.
fn overlaps(b: [f64; 4], cell: [f64; 4]) -> bool {
    b[0] < cell[2] + LEAN_M && b[2] > cell[0] - LEAN_M && b[1] < cell[3] + LEAN_M && b[3] > cell[1] - LEAN_M
}

/// How far a plant's leaves stand out from its foot (m).
fn reach(p: &GroundPlant) -> f64 {
    let sp = &table()[p.species as usize];
    f64::from(0.5 * sp.spread_m[1] * p.scale[0].max(p.scale[2]) + sp.height_m[1] * p.scale[1] * p.lean.abs())
}

fn length(line: &[P2]) -> f64 {
    line.windows(2).map(|s| (s[1][0] - s[0][0]).hypot(s[1][1] - s[0][1])).sum()
}

fn area(ring: &[P2]) -> f64 {
    let n = ring.len();
    0.5 * (0..n).map(|k| ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1]).sum::<f64>().abs()
}

/// The point `s` metres along a line, and the line's direction there.
fn along(line: &[P2], mut s: f64) -> (P2, P2) {
    let mut last = (line[0], [1.0, 0.0]);
    for p in line.windows(2) {
        let (d, l) = ([p[1][0] - p[0][0], p[1][1] - p[0][1]], length(p));
        if l <= 0.0 {
            continue;
        }
        let t = [d[0] / l, d[1] / l];
        if s <= l {
            return ([p[0][0] + t[0] * s, p[0][1] + t[1] * s], t);
        }
        s -= l;
        last = (p[1], t);
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(_: f64, _: f64, _: Option<P2>) -> (f64, [f32; 2]) {
        (2.0, [0.1, 0.0])
    }

    fn square(id: &str, side: f64, species: &str, cover: f64) -> Planting {
        Planting {
            id: id.into(),
            outline: vec![[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]],
            plants: vec![(species.into(), 1.0)],
            cover,
            ..Default::default()
        }
    }

    fn planted(list: Vec<Planting>, cell: [f64; 4]) -> Vec<GroundPlant> {
        let mut store = Store::default();
        store.set("test", list).unwrap();
        let mut out = vec![];
        store.plant(&flat, &[], cell, &mut out);
        out
    }

    const CELL: [f64; 4] = [0.0, 0.0, 32.0, 32.0];

    /// The part of `inner` ([lo, hi] both ways) under the plants' own triangles.
    fn covered(plants: &[GroundPlant], inner: [f64; 2]) -> f64 {
        const STEP: f64 = 0.004;
        let n = ((inner[1] - inner[0]) / STEP) as usize;
        let mut hit = vec![false; n * n];
        for p in plants {
            let Site::Area(forms) = p.site else { panic!("not a planted plant") };
            let m = super::super::grow(&table()[p.species as usize], u32::from(forms[1]), 0);
            let (s, c) = (f64::from(p.yaw).sin(), f64::from(p.yaw).cos());
            let at = |v: u32| {
                let q = m.v[v as usize].pos;
                let (x, z) = (f64::from(q[0] * p.scale[0]), f64::from(q[2] * p.scale[2]));
                [(p.pos[0] + c * x + s * z - inner[0]) / STEP, (p.pos[2] - s * x + c * z - inner[0]) / STEP]
            };
            for t in m.i.chunks_exact(3) {
                let [a, b, c] = [at(t[0]), at(t[1]), at(t[2])];
                let d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
                if d.abs() < 1e-9 {
                    continue;
                }
                let span = |k: usize| {
                    let (lo, hi) = (a[k].min(b[k]).min(c[k]).max(0.0), a[k].max(b[k]).max(c[k]).max(0.0));
                    lo.floor() as usize..(hi.ceil() as usize).min(n)
                };
                for i in span(0) {
                    for j in span(1) {
                        let (x, z) = (i as f64 + 0.5, j as f64 + 0.5);
                        let u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (z - a[1])) / d;
                        let v = ((b[0] - a[0]) * (z - a[1]) - (x - a[0]) * (b[1] - a[1])) / d;
                        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                            hit[i * n + j] = true;
                        }
                    }
                }
            }
        }
        hit.iter().filter(|h| **h).count() as f64 / hit.len() as f64
    }

    #[test]
    fn planted_areas_cover_the_ground_they_ask_for() {
        for (species, cover) in [("poa", 0.3), ("dandelion", 0.6), ("sowthistle", 0.4)] {
            let plants = planted(vec![square("a", 5.0, species, cover)], CELL);
            let got = covered(&plants, [0.5, 4.5]);
            assert!((got - cover).abs() < 0.06, "{species}: asked {cover}, {} plants cover {got:.3}", plants.len());
        }
    }

    #[test]
    fn planted_areas_stand_the_same_whichever_cell_is_cooked() {
        let line = Planting { id: "joint".into(), line: vec![[1.0, 6.0], [9.0, 6.0], [9.0, 9.0]], width_m: 0.04, plants: vec![("moss".into(), 1.0)], cover: 0.5, ..Default::default() };
        let list = || vec![square("a", 5.0, "poa", 0.3), line.clone()];
        let whole = planted(list(), CELL);
        let mut parts = planted(list(), [0.0, 0.0, 3.0, 32.0]);
        parts.extend(planted(list(), [3.0, 0.0, 32.0, 32.0]));
        let key = |p: &GroundPlant| (p.species, p.pos.map(f64::to_bits));
        let sorted = |mut v: Vec<GroundPlant>| {
            v.sort_by_key(key);
            v
        };
        assert_eq!(sorted(whole.clone()), sorted(parts));
        // its neighbour gone, a planting keeps its plants; another id moves them
        let alone = planted(vec![square("a", 5.0, "poa", 0.3)], CELL);
        assert_eq!(alone, whole[..alone.len()]);
        assert_ne!(alone, planted(vec![square("b", 5.0, "poa", 0.3)], CELL));
        let moss: Vec<_> = whole[alone.len()..].iter().collect();
        assert!(moss.len() > 20 && moss.iter().all(|p| {
            let on = |a, b| seg_distance(p.pos[0], p.pos[2], a, b) < 0.0201;
            on([1.0, 6.0], [9.0, 6.0]) || on([9.0, 6.0], [9.0, 9.0])
        }), "a joint's plants keep to the joint");
    }

    #[test]
    fn planted_areas_leave_bare_ground_bare_and_take_the_streets_place() {
        let bare = Planting { id: "path".into(), outline: vec![[2.0, 0.0], [3.0, 0.0], [3.0, 5.0], [2.0, 5.0]], bare: true, ..Default::default() };
        let mut store = Store::default();
        store.set("yard", vec![square("a", 5.0, "sowthistle", 0.6), bare]).unwrap();
        let at = |x: f64| GroundPlant { species: 0, site: Site::Crack, pos: [x, 0.0, 2.0], yaw: 0.0, scale: [1.0; 3], lean: 0.0, tint: [1.0; 3], grad: [0.0; 2], seed: 1 };
        let mut out = vec![at(1.0), at(2.5), at(9.0)];
        store.plant(&flat, &[], CELL, &mut out);
        assert_eq!(out.iter().filter(|p| p.site == Site::Crack).map(|p| p.pos[0]).collect::<Vec<_>>(), [9.0]);
        let plants: Vec<_> = out.iter().filter(|p| p.site != Site::Crack).collect();
        assert!(plants.len() > 20);
        for p in plants {
            let gap = (2.0 - p.pos[0]).max(p.pos[0] - 3.0);
            assert!(gap >= reach(p), "a plant {gap:.2} m from the path reaches {:.2} m", reach(p));
            assert_eq!((p.pos[1], p.grad), (2.0, [0.1, 0.0]), "on the drawn ground");
        }
    }

    /// A bed on a roof leaves the street under it alone, and a bed on the roof's own level or
    /// just over the ground takes the place of what stands in it.
    #[test]
    fn planted_areas_at_a_level_leave_the_plants_of_other_storeys() {
        let weed = |y: f64| GroundPlant { species: index("dandelion").unwrap() as u16, site: Site::Crack, pos: [2.0, y, 2.0], yaw: 0.0, scale: [1.0; 3], lean: 0.0, tint: [1.0; 3], grad: [0.0; 2], seed: 1 };
        let left = |p: Planting, y: f64| {
            let mut store = Store::default();
            store.set("roof", vec![p]).unwrap();
            let mut out = vec![weed(y)];
            store.plant(&flat, &[], CELL, &mut out);
            out.iter().any(|p| p.site == Site::Crack)
        };
        let bed = |level: Option<f64>| Planting { level_m: level, ..square("bed", 5.0, "poa", 0.3) };
        assert!(left(bed(Some(9.0)), 2.0), "the street under a roof bed");
        assert!(left(bed(Some(2.0)), 9.0), "a deck over a bed");
        assert!(!left(bed(Some(2.02)), 2.0) && !left(bed(None), 2.0), "the ground it stands on");
        let path = |level: Option<f64>| Planting { bare: true, plants: vec![], cover: 0.0, ..bed(level) };
        assert!(left(path(Some(9.0)), 2.0) && !left(path(Some(2.0)), 2.0));
        // a path on the ground clears the ground's bed and not the roof's
        for (level, kept) in [(None, false), (Some(2.1), false), (Some(9.0), true)] {
            assert_eq!(!planted(vec![bed(level), Planting { id: "path".into(), ..path(None) }], CELL).is_empty(), kept, "{level:?}");
        }
    }

    #[test]
    fn planted_areas_keep_the_height_they_ask_for() {
        let mut p = square("a", 5.0, "sowthistle", 0.5);
        p.height_m = Some([0.3, 0.5]);
        p.level_m = Some(7.5);
        let id = index("sowthistle").unwrap();
        let plants = planted(vec![p], CELL);
        assert!(plants.len() > 10);
        for p in plants {
            let Site::Area(forms) = p.site else { panic!() };
            let tops = forms.map(|v| sizes(id)[v as usize].0 * p.scale[1]);
            assert!(tops.iter().all(|t| *t <= 0.5001) && tops[0].max(tops[1]) > 0.25, "{tops:?}");
            assert_eq!((p.pos[1], p.grad), (7.5, [0.0; 2]), "a level planting is flat at its level");
        }
    }

    /// (`EO_PLANTINGS=<file>`) Checks a file of plantings, a list or an object's `plantings`,
    /// in any level metres, and prints how many plants each one holds.
    #[test]
    fn a_file_of_plantings_can_be_planted() {
        let Ok(file) = std::env::var("EO_PLANTINGS") else { return };
        let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
        let list = from_json(&v.get_mut("plantings").map(serde_json::Value::take).unwrap_or(v).to_string()).unwrap();
        for p in &list {
            Area::new(p.clone()).unwrap_or_else(|e| panic!("{}: {e:#}", p.id));
        }
        let plants = planted(list.clone(), [-512.0, -512.0, 512.0, 512.0]);
        let mut store = Store::default();
        store.set("file", list).unwrap();
        for a in &store.sources["file"] {
            let n = plants.iter().filter(|p| a.touches(p.pos[0], p.pos[2], 0.0)).count();
            println!("{}: {n} plants stand on it", a.spec.id);
        }
        println!("{} plants in all", plants.len());
    }

    #[test]
    fn planted_areas_added_changed_and_removed_name_only_the_cells_they_touch() {
        let mut store = Store::default();
        let (here, far) = ([0.0, 0.0, 32.0, 32.0], [96.0, 96.0, 128.0, 128.0]);
        let changed = |s: &Store, since| (s.changed_since(since, here), s.changed_since(since, far));
        store.set("editor", vec![square("a", 5.0, "poa", 0.3)]).unwrap();
        assert_eq!(changed(&store, 0), (true, false), "added");
        let mut away = square("b", 5.0, "poa", 0.3);
        away.outline.iter_mut().for_each(|p| *p = [p[0] + 100.0, p[1] + 100.0]);
        store.set("editor", vec![square("a", 5.0, "poa", 0.3), away.clone()]).unwrap();
        assert_eq!(changed(&store, 1), (false, true), "another added: the first is as it was");
        store.set("editor", vec![square("a", 5.0, "poa", 0.4), away.clone()]).unwrap();
        assert_eq!(changed(&store, 2), (true, false), "changed");
        store.set("editor", vec![away]).unwrap();
        assert_eq!(changed(&store, 3), (true, false), "removed");
        assert_eq!(changed(&store, 4), (false, false));
        // a plant leans in from a neighbouring cell
        assert!(store.changed_since(0, [8.0, 0.0, 40.0, 32.0]) && !store.changed_since(0, [-64.0, 0.0, -32.0, 32.0]));
    }

    #[test]
    fn a_planting_that_cannot_be_planted_is_refused_and_changes_nothing() {
        let mut store = Store::default();
        store.set("yard", vec![square("a", 5.0, "poa", 0.3)]).unwrap();
        let base = || square("b", 5.0, "poa", 0.3);
        for (bad, why) in [
            (Planting { plants: vec![("rose".into(), 1.0)], ..base() }, "no ground plant rose"),
            (Planting { plants: vec![("ivy".into(), 1.0)], ..base() }, "climbs a wall"),
            (Planting { plants: vec![], ..base() }, "name its plants"),
            (Planting { cover: 1.0, ..base() }, "at most 0.95"),
            (Planting { height_m: Some([2.0, 3.0]), ..base() }, "m tall"),
            (Planting { line: vec![[0.0, 0.0], [1.0, 0.0]], ..base() }, "one of the two"),
            (Planting { outline: vec![[0.0, 0.0], [1.0, 0.0]], ..base() }, "three corners"),
            (Planting { bare: true, ..base() }, "takes no plants"),
            (square("b", 200.0, "moss", 0.95), "lower its cover"),
        ] {
            let err = format!("{:#}", store.set("yard", vec![bad]).unwrap_err());
            assert!(err.contains(why) && err.contains("yard: planting b"), "{err}");
        }
        assert!(store.set("yard", vec![base(), base()]).is_err(), "an id twice");
        assert_eq!((store.revision, store.sources["yard"].len()), (1, 1));
        store.set("yard", vec![]).unwrap();
        assert!(store.sources.is_empty());
        let read = from_json(r#"[{"id":"p","outline":[[0,0],[1,0],[1,1]],"plants":[["poa",3],["moss",1]],"cover":0.4,"patch_m":1.5}]"#).unwrap();
        assert_eq!((read[0].plants.len(), read[0].patch_m), (2, Some(1.5)));
        assert!(from_json(r#"[{"id":"p","colour":"red"}]"#).is_err());
    }
}
