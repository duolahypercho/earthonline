//! (`--front-fittings`, off) Which box parts of a planned front a library item stands in for, from
//! the data table `eo-kit/data/fittings.json`: the fit, the replaced parts, and what varies from
//! one building to the next. A rule with a `run` lays whole pieces at true size along a planned
//! rail, parapet or pipe and cuts the end one. Pure: eo-render `fittings` draws the items.

use std::sync::atomic::{AtomicBool, Ordering};

use serde::Deserialize;

use crate::elevation::{Part, Shape};
use crate::frame::Basis;
use crate::js::JExt;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// `--front-fittings` / `--no-front-fittings`.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The parts of a kind, or with a meta `part` name, in either list.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Select {
    pub kinds: Vec<String>,
    pub parts: Vec<String>,
}

impl Select {
    fn takes(&self, p: &Part) -> bool {
        self.kinds.iter().any(|k| *k == p.kind) || p.meta.s("part").is_some_and(|m| self.parts.iter().any(|n| n == m))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum At {
    Bottom,
    Centre,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Plane {
    Wall,
    Front,
    Back,
    /// Halfway through the anchor's thickness.
    Middle,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    pub at: [f64; 3],
    pub color: [f64; 3],
    pub candela: f64,
    pub open_h: f64,
    pub hours: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunKind {
    /// Along a sloped or level handrail, sheared to its pitch (verticals stay vertical).
    Rail,
    /// One item standing under each anchor part.
    Post,
    /// Along a parapet's coping.
    Cap,
    /// Up a downpipe.
    Pipe,
    /// Over each step of a stair: a length of the item cut to the step's width, from another place
    /// along it on every step. The item's origin lies on the step's top front edge; its box stays.
    Step,
}

/// How far a step's piece runs into the wall beside the step, and how near that wall is (m).
const STEP_INTO_WALL_M: f64 = 0.01;
const STEP_WALL_NEAR_M: f64 = 0.008;

/// The gap from a step's end at `s` to a wall that stands over its tread there. None: the end is open.
fn beside_step(parts: &[Part], step: &Part, s: f64, right: bool) -> Option<f64> {
    let gap = |p: &Part| if right { p.s0 - s } else { s - p.s1 };
    let walls = parts.iter().filter(|p| p.edge == step.edge && p.kind != step.kind && p.is_box() && p.y0 < step.y1 + 0.05 && p.y1 > step.y1 + 0.3);
    walls.filter(|p| p.w0 < step.w1 - 0.02 && p.w1 > step.w1 - 0.1).map(gap).filter(|g| g.abs() <= STEP_WALL_NEAR_M).min_by(|a, b| a.total_cmp(b))
}

/// How an item follows a planned run. Lengths in the item's GLB frame (m).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub kind: RunKind,
    /// The slice of the item that repeats, on its x axis (a pipe: on y).
    #[serde(default)]
    pub piece: [f64; 2],
    /// Rail: the model's own rise over run.
    #[serde(default)]
    pub model_slope: f64,
    /// Rail: the planned pitches taken, degrees, the upper end excluded.
    #[serde(default)]
    pub pitch_deg: Option<[f64; 2]>,
    /// Rail, post: the hand rail's top above the line the item's origin stands on.
    #[serde(default)]
    pub top_m: f64,
    /// The origin below the planned line: one value, or one per variant.
    #[serde(default)]
    pub sink_m: Vec<f64>,
    /// Cap: the wall thicknesses under the coping it goes over.
    #[serde(default)]
    pub wall_m: Option<[f64; 2]>,
}

/// An invented house number in an item's blank cells. `centre`, `width`, `height`: the digit field
/// in the GLB frame.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Digits {
    pub centre: [f64; 3],
    pub width: f64,
    pub height: f64,
    pub cells: u32,
    /// First and last number drawn. No recorded address may lie between them.
    pub numbers: [u32; 2],
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub id: String,
    /// Building archetypes it applies to (none: any).
    #[serde(default)]
    pub archetypes: Vec<String>,
    pub anchor: Select,
    #[serde(default)]
    pub fit_width: Option<[f64; 2]>,
    #[serde(default)]
    pub fit_height: Option<[f64; 2]>,
    pub at: At,
    pub w: Plane,
    pub replaces: Select,
    #[serde(default)]
    pub margin_m: f64,
    pub variants: Vec<String>,
    /// `#rrggbb` multiplied onto the item's colour (none: as made).
    #[serde(default)]
    pub paints: Vec<String>,
    /// The item's materials that take the paint, by the first word of their names (none: all).
    #[serde(default)]
    pub paint_on: Vec<String>,
    #[serde(default)]
    pub tilt_deg: f64,
    #[serde(default)]
    pub drop_m: f64,
    #[serde(default)]
    pub lod: u32,
    #[serde(default)]
    pub light: Option<Light>,
    /// The anchor's edge must also carry one of these parts (none: any edge).
    #[serde(default)]
    pub on: Option<Select>,
    #[serde(default)]
    pub run: Option<Run>,
    #[serde(default)]
    pub digits: Option<Digits>,
    /// Half the item's width and the wall left beside it (m). Where its anchor hangs past the end
    /// of a wall the item moves onto the wall, or stays off where no wall near it is long enough.
    #[serde(default)]
    pub clear_m: Option<f64>,
    /// A door's leaf, turned with the front door by the game. The item's origin is its hinge edge,
    /// from which it runs along +x; over a leaf hung from the other side it is turned round, so
    /// both its faces are finished. The anchor carries the `hinge`.
    #[serde(default)]
    pub swings: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Table {
    pub rules: Vec<Rule>,
}

/// The library key of an item's detail level.
pub fn library_key(asset: &str, lod: u32) -> String {
    if lod == 0 { asset.to_string() } else { format!("{asset}_lod{lod}") }
}

/// The table's bytes (None: unreadable).
pub fn table_bytes() -> Option<Vec<u8>> {
    std::fs::read(eo_data::native_dir().join("eo-kit/data/fittings.json")).ok()
}

/// The part of an item a run keeps, and the slope it is sheared to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    /// Cut along the item's y (a pipe), else along its x.
    pub up: bool,
    pub lo: f64,
    pub hi: f64,
    /// y += shear * (x - pivot)
    pub shear: f64,
    pub pivot: f64,
}

/// One item on one front.
#[derive(Clone, Copy, Debug)]
pub struct Fitted {
    pub rule: usize,
    pub basis: Basis,
    /// The item's origin on the basis, and its world height.
    pub s: f64,
    pub y: f64,
    pub w: f64,
    pub variant: usize,
    pub paint: usize,
    /// About the wall's normal (radians), and down (m).
    pub tilt: f64,
    pub drop: f64,
    /// A run's piece (none: the whole item).
    pub cut: Option<Cut>,
    /// The number in its digit field (0: no field).
    pub number: u32,
    /// Turned half round about its upright: its back is to the street.
    pub turned: bool,
}

impl Rule {
    /// Whether the item's material `name` (`<library path>/<word>:<type>`) takes the rule's paint.
    pub fn paints_material(&self, name: &str) -> bool {
        let own = name.rsplit('/').next().unwrap_or(name);
        self.paint_on.is_empty() || self.paint_on.iter().any(|w| own.split(':').next() == Some(w.as_str()))
    }
}

/// The building's own id and a name, mixed.
fn seed(building: &str, name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in building.bytes().chain([b'/']).chain(name.bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    // FNV's low bits follow the last bytes too closely
    h = (h ^ (h >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

/// What a building's own id gives one rule there: variant, paint, tilt and drop.
pub fn variety(building: &str, rule: &Rule) -> (usize, usize, f64, f64) {
    let h = seed(building, &rule.id);
    let unit = |shift: u32| ((h >> shift) & 0xffff) as f64 / 65535.0;
    let pick = |shift: u32, n: usize| ((h >> shift) & 0xffff) as usize % n.max(1);
    let tilt = (unit(32) * 2.0 - 1.0) * rule.tilt_deg.to_radians();
    (pick(0, rule.variants.len()), pick(16, rule.paints.len()), tilt, unit(48) * rule.drop_m)
}

/// The pieces that cover `length` from 0, each at true size: (the item origin's place on the
/// run, the lowest and highest item coordinate kept). The cut one is at the far end, or at the
/// start (`from_end`).
pub fn lay(length: f64, piece: [f64; 2], from_end: bool) -> Vec<(f64, f64, f64)> {
    let [a, b] = piece;
    let p = b - a;
    if !(p > 0.0 && length > 0.001) {
        return vec![];
    }
    // (a remainder under 1 mm is left open)
    let n = ((length - 0.001) / p).ceil().max(1.0) as usize;
    (0..n)
        .map(|i| {
            let done = i as f64 * p;
            let kept = p.min(length - done);
            if from_end { (length - done - b, b - kept, b) } else { (done - a, a, a + kept) }
        })
        .collect()
}

/// A part's middle in the world: [x, y, z].
fn middle(p: &Part) -> [f64; 3] {
    let (x, z) = p.basis.at((p.s0 + p.s1) / 2.0, (p.w0 + p.w1) / 2.0);
    [x, (p.y0 + p.y1) / 2.0, z]
}

/// The part's middle lies within `margin` of the plan segment a-b and inside the heights `y`.
fn near_run(p: &Part, a: (f64, f64), b: (f64, f64), y: [f64; 2], margin: f64) -> bool {
    let m = middle(p);
    if m[1] < y[0] || m[1] > y[1] {
        return false;
    }
    let (dx, dz) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dz * dz;
    let t = if len2 > 0.0 { (((m[0] - a.0) * dx + (m[2] - a.1) * dz) / len2).clamp(0.0, 1.0) } else { 0.0 };
    (m[0] - a.0 - dx * t).hypot(m[2] - a.1 - dz * t) <= margin
}

/// A handrail's top at its two ends along s: a plate of [s, y] points, else a level box.
fn top_line(p: &Part) -> [f64; 2] {
    [p.s0, p.s1].map(|end| match &p.shape {
        Shape::Plate(points) => points.iter().filter(|q| (q[0] - end).abs() < 1e-6).map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max),
        _ => p.y1,
    })
}

fn on_edge(rule: &Rule, parts: &[Part], edge: Option<usize>) -> bool {
    rule.on.as_ref().is_none_or(|on| parts.iter().any(|q| q.edge == edge && on.takes(q)))
}

/// One run rule on one front. `like` carries the rule, variant, paint, tilt and drop.
fn fit_run(rule: &Rule, run: &Run, building: &str, parts: &[Part], like: Fitted, out: &mut Vec<Fitted>, replaced: &mut [bool]) {
    let from_end = seed(building, &format!("{}/end", rule.id)) & 1 == 1;
    let sink = run.sink_m.get(like.variant).or(run.sink_m.first()).copied().unwrap_or(0.0);
    // a run is welded or bedded: only a post leans
    let still = Fitted { tilt: 0.0, drop: 0.0, ..like };
    let mut anchors: Vec<(usize, &Part)> = parts.iter().enumerate().filter(|(_, p)| rule.anchor.takes(p) && on_edge(rule, parts, p.edge)).collect();
    // the upper bar of a rail first
    anchors.sort_by(|a, b| b.1.y1.total_cmp(&a.1.y1));
    let mut rails: Vec<&Part> = vec![];
    for (i, p) in anchors {
        match run.kind {
            RunKind::Post => {
                let (s, w) = ((p.s0 + p.s1) / 2.0, (p.w0 + p.w1) / 2.0);
                out.push(Fitted { basis: p.basis, s, w, y: p.y1 - run.top_m - sink, ..like });
                replaced[i] = true;
            }
            RunKind::Rail => {
                let m = middle(p);
                if rails.iter().any(|q| q.edge == p.edge && (middle(q)[0] - m[0]).hypot(middle(q)[2] - m[2]) < 0.1) {
                    continue;
                }
                let top = top_line(p);
                let length = p.s1 - p.s0;
                let slope = (top[1] - top[0]).abs() / length;
                let pitch = slope.atan().to_degrees();
                if !(length > 0.05 && run.pitch_deg.is_some_and(|[lo, hi]| pitch >= lo && pitch < hi)) {
                    continue;
                }
                rails.push(p);
                // from the low end, up
                let (s_low, way) = if top[0] <= top[1] { (p.s0, 1.0) } else { (p.s1, -1.0) };
                let w = (p.w0 + p.w1) / 2.0;
                let start = p.basis.at(s_low, w);
                let end = p.basis.at(s_low + way * length, w);
                let u = [p.basis.u[0] * way, p.basis.u[1] * way];
                let basis = Basis { origin: [start.0, start.1], u, n: [-u[1], u[0]] };
                let low = top[0].min(top[1]) - run.top_m - sink;
                for (r, lo, hi) in lay(length, run.piece, from_end) {
                    let cut = Cut { up: false, lo, hi, shear: slope - run.model_slope, pivot: run.piece[0] };
                    out.push(Fitted { basis, s: r, w: 0.0, y: low + slope * (r + run.piece[0]), cut: Some(cut), ..still });
                }
                let heights = [low - 0.1, top[0].max(top[1]) + 0.1];
                for (q, gone) in parts.iter().zip(replaced.iter_mut()) {
                    if q.edge == p.edge && rule.replaces.takes(q) && near_run(q, start, end, heights, rule.margin_m) {
                        *gone = true;
                    }
                }
            }
            RunKind::Cap => {
                // the coping's profile runs from the wall's inner face out by the same overhang
                let thick = -(p.w0 + p.w1);
                if !(matches!(p.shape, Shape::Profile(_)) && p.edge.is_some() && run.wall_m.is_none_or(|[lo, hi]| thick >= lo - 1e-6 && thick <= hi + 1e-6)) {
                    continue;
                }
                let w = (p.w0 + p.w1) / 2.0;
                for (r, lo, hi) in lay(p.s1 - p.s0, run.piece, from_end) {
                    let cut = Cut { up: false, lo, hi, shear: 0.0, pivot: 0.0 };
                    out.push(Fitted { basis: p.basis, s: p.s0 + r, w, y: p.y0 - sink, cut: Some(cut), ..still });
                }
                let (a, b) = (p.basis.at(p.s0, w), p.basis.at(p.s1, w));
                for (q, gone) in parts.iter().zip(replaced.iter_mut()) {
                    if q.edge == p.edge && rule.replaces.takes(q) && near_run(q, a, b, [p.y0 - 0.1, p.y1 + 0.1], rule.margin_m) {
                        *gone = true;
                    }
                }
            }
            RunKind::Step => {
                let into = |s: f64, right: bool| beside_step(parts, p, s, right).map_or(0.0, |gap| gap + STEP_INTO_WALL_M);
                let (a, b) = (p.s0 - into(p.s0, false), p.s1 + into(p.s1, true));
                let spare = run.piece[1] - run.piece[0] - (b - a);
                if spare < 0.0 {
                    continue;
                }
                let slid = (seed(building, &format!("{}/{:.2}", rule.id, p.y1)) & 0xffff) as f64 / 65535.0;
                let lo = run.piece[0] + spare * slid;
                let cut = Cut { up: false, lo, hi: lo + b - a, shear: 0.0, pivot: 0.0 };
                out.push(Fitted { basis: p.basis, s: a - lo, w: p.w1, y: p.y1 - sink, cut: Some(cut), ..still });
                let front = (p.basis.at(p.s0, p.w1), p.basis.at(p.s1, p.w1));
                for (q, gone) in parts.iter().zip(replaced.iter_mut()) {
                    if q.edge == p.edge && rule.replaces.takes(q) && near_run(q, front.0, front.1, [p.y1 - 0.1, p.y1 + 0.1], rule.margin_m) {
                        *gone = true;
                    }
                }
            }
            RunKind::Pipe => {
                let s = (p.s0 + p.s1) / 2.0;
                for (r, lo, hi) in lay(p.y1 - p.y0, run.piece, from_end) {
                    let cut = Cut { up: true, lo, hi, shear: 0.0, pivot: 0.0 };
                    out.push(Fitted { basis: p.basis, s, w: 0.0, y: p.y0 + r, cut: Some(cut), ..still });
                }
                let at = p.basis.at(s, (p.w0 + p.w1) / 2.0);
                for (q, gone) in parts.iter().zip(replaced.iter_mut()) {
                    if q.edge == p.edge && rule.replaces.takes(q) && near_run(q, at, at, [p.y0 - 0.05, p.y1 + 0.05], rule.margin_m) {
                        *gone = true;
                    }
                }
            }
        }
    }
}

/// The anchor rectangle: [s0, s1, y0, y1], and the lead part's w range.
struct Rect {
    edge: Option<usize>,
    basis: Basis,
    r: [f64; 4],
    w: [f64; 2],
    lead: bool,
}

/// The farthest an item moves to stand on a wall whole (m).
const ONTO_WALL_M: f64 = 0.35;

/// The place nearest to `s` where an item that needs `clear` of wall to each side hangs on edge
/// `edge` at height `y`: `s` itself where the wall goes on that far, else clear of everything that
/// stands out of the wall there but what the item replaces. None: no wall near it is long enough.
fn on_wall(parts: &[Part], replaced: &[bool], edge: Option<usize>, s: f64, y: f64, clear: f64) -> Option<f64> {
    let here = |p: &&Part| p.edge == edge && p.y0 < y && p.y1 > y;
    let mut walls: Vec<[f64; 2]> = parts.iter().filter(here).filter(|p| p.kind == "wall" && p.w1.abs() < 0.01).map(|p| [p.s0, p.s1]).collect();
    walls.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut whole: Vec<[f64; 2]> = vec![];
    for w in walls {
        match whole.last_mut().filter(|l| w[0] <= l[1] + 0.002) {
            Some(l) => l[1] = l[1].max(w[1]),
            None => whole.push(w),
        }
    }
    // (a wall drawn some other way than as boxes says nothing about its ends)
    if whole.is_empty() || whole.iter().any(|w| s - clear >= w[0] - 1e-6 && s + clear <= w[1] + 1e-6) {
        return Some(s);
    }
    for p in parts.iter().zip(replaced).filter(|(p, gone)| !**gone && p.w1 > 0.015).map(|(p, _)| p).filter(here) {
        whole = whole.into_iter().flat_map(|[a, b]| [[a, b.min(p.s0)], [a.max(p.s1), b]].into_iter().filter(|w| w[1] > w[0]).collect::<Vec<_>>()).collect();
    }
    whole
        .into_iter()
        .filter(|w| w[1] - w[0] >= 2.0 * clear - 1e-9)
        .map(|w| s.clamp(w[0] + clear, (w[1] - clear).max(w[0] + clear)))
        .filter(|at| (at - s).abs() <= ONTO_WALL_M)
        .min_by(|a, b| (a - s).abs().total_cmp(&(b - s).abs()))
}

/// Where along the wall the anchor in `rect` has its hinge.
fn hinge_s(rule: &Rule, parts: &[Part], rect: &Rect) -> Option<f64> {
    let on = |p: &&Part| p.edge == rect.edge && rule.anchor.takes(p) && p.s0 >= rect.r[0] - 1e-6 && p.s1 <= rect.r[1] + 1e-6;
    parts.iter().filter(on).find_map(|p| Some(p.meta.get("hinge")?.num("s")))
}

/// The items that fit `parts`, and which parts they replace. A rule whose items are not loaded
/// (`has`), or whose rectangle is out of its range, leaves the boxes.
pub fn fit(table: &Table, has: &dyn Fn(&str) -> bool, archetype: &str, building: &str, parts: &[Part]) -> (Vec<Fitted>, Vec<bool>) {
    let mut out = vec![];
    let mut replaced = vec![false; parts.len()];
    for (k, rule) in table.rules.iter().enumerate() {
        if !(rule.archetypes.is_empty() || rule.archetypes.iter().any(|a| a == archetype)) || rule.variants.is_empty() {
            continue;
        }
        let (variant, paint, tilt, drop) = variety(building, rule);
        if !has(&rule.variants[variant]) {
            continue;
        }
        let number = rule.digits.as_ref().map_or(0, |d| d.numbers[0] + (seed(building, "number") % u64::from(d.numbers[1].saturating_sub(d.numbers[0]) + 1)) as u32);
        if let Some(run) = &rule.run {
            let basis = Basis { origin: [0.0; 2], u: [1.0, 0.0], n: [0.0, 1.0] };
            let like = Fitted { rule: k, basis, s: 0.0, y: 0.0, w: 0.0, variant, paint, tilt, drop, cut: None, number, turned: false };
            fit_run(rule, run, building, parts, like, &mut out, &mut replaced);
            continue;
        }
        // the anchor's parts, joined where they touch on one edge
        let mut rects: Vec<Rect> = vec![];
        for p in parts.iter().filter(|p| rule.anchor.takes(p)) {
            let lead = rule.anchor.kinds.first().is_some_and(|k| *k == p.kind) || p.meta.s("part").is_some_and(|m| rule.anchor.parts.first().is_some_and(|f| f == m));
            let mut new = Rect { edge: p.edge, basis: p.basis, r: [p.s0, p.s1, p.y0, p.y1], w: [p.w0, p.w1], lead };
            let touches = |a: &Rect, b: &Rect| a.edge == b.edge && a.r[0] <= b.r[1] + 0.05 && b.r[0] <= a.r[1] + 0.05 && a.r[2] <= b.r[3] + 0.05 && b.r[2] <= a.r[3] + 0.05;
            while let Some(i) = rects.iter().position(|o| touches(o, &new)) {
                let o = rects.swap_remove(i);
                new.r = [new.r[0].min(o.r[0]), new.r[1].max(o.r[1]), new.r[2].min(o.r[2]), new.r[3].max(o.r[3])];
                if o.lead && !new.lead {
                    (new.w, new.lead) = (o.w, true);
                }
            }
            rects.push(new);
        }
        rects.sort_by(|a, b| a.edge.cmp(&b.edge).then(a.r[0].total_cmp(&b.r[0])));
        for rect in rects {
            let [s0, s1, y0, y1] = rect.r;
            let within = |range: Option<[f64; 2]>, v: f64| range.is_none_or(|[lo, hi]| v >= lo - 1e-6 && v <= hi + 1e-6);
            if !(within(rule.fit_width, s1 - s0) && within(rule.fit_height, y1 - y0) && on_edge(rule, parts, rect.edge)) {
                continue;
            }
            let m = rule.margin_m;
            for (p, gone) in parts.iter().zip(&mut replaced) {
                let (s, y) = ((p.s0 + p.s1) / 2.0, (p.y0 + p.y1) / 2.0);
                if p.edge == rect.edge && s >= s0 - m && s <= s1 + m && y >= y0 - m && y <= y1 + m && rule.replaces.takes(p) {
                    *gone = true;
                }
            }
            let w = match rule.w {
                Plane::Wall => 0.0,
                Plane::Front => rect.w[1],
                Plane::Back => rect.w[0],
                Plane::Middle => (rect.w[0] + rect.w[1]) / 2.0,
            };
            let y = if rule.at == At::Bottom { y0 } else { (y0 + y1) / 2.0 };
            let middle = (s0 + s1) / 2.0;
            let Some(s) = rule.clear_m.map_or(Some(middle), |clear| on_wall(parts, &replaced, rect.edge, middle, y, clear)) else { continue };
            // a leaf hangs at its hinge edge
            let turned = rule.swings && hinge_s(rule, parts, &rect).is_some_and(|at| at > middle);
            let s = if rule.swings { if turned { s1 } else { s0 } } else { s };
            out.push(Fitted { rule: k, basis: rect.basis, s, y, w, variant, paint, tilt, drop, cut: None, number, turned });
        }
    }
    (out, replaced)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elevation::{PartArgs, Plan};
    use serde_json::json;

    fn table() -> Table {
        serde_json::from_slice(&table_bytes().expect("the table")).expect("parses")
    }

    fn garage(width: f64) -> Vec<Part> {
        let mut plan = Plan::empty();
        let basis = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let (s0, s1) = (1.0, 1.0 + width);
        for (kind, a, b, y0, part) in [
            ("roller-guide", s0, s0 + 0.08, 3.0, None),
            ("roller-door", s0 + 0.08, s1 - 0.08, 3.02, None),
            ("roller-guide", s1 - 0.08, s1, 3.0, None),
            ("trim", s0 - 0.1, s0, 3.0, Some("garage-casing")),
            ("course", s0 + 0.2, s0 + 0.6, 3.5, Some("door-panel")),
            // the box door's row of lites
            ("frame", s0 + 0.2, s0 + 0.7, 4.7, None),
            ("glass", s0 + 0.25, s0 + 0.65, 4.7, Some("garage-lites")),
            // the entry door's panel, further along
            ("course", s1 + 0.8, s1 + 1.2, 3.5, Some("door-panel")),
        ] {
            let meta = part.map_or_else(|| json!({}), |p| json!({ "part": p }));
            plan.add_box(&basis, PartArgs::new(kind, "roller", a, b, y0, 5.15, -0.12, -0.08).edge(0).meta(meta));
        }
        plan.parts
    }

    #[test]
    fn a_door_fits_the_plans_opening_and_takes_only_its_boxes() {
        let (items, gone) = fit(&table(), &|_| true, "stucco-row", "sf-building-1", &garage(2.55));
        assert_eq!(items.len(), 1);
        assert!((items[0].s - 2.275).abs() < 1e-9 && (items[0].y - 3.0).abs() < 1e-9 && (items[0].w + 0.08).abs() < 1e-9);
        assert_eq!(gone, [true, true, true, true, true, true, true, false]);
        // a Doelger front's opening, the item's trim still inside its reveals
        let (wide, _) = fit(&table(), &|_| true, "stucco-row", "sf-building-1", &garage(2.7));
        assert_eq!(wide.len(), 1);
    }

    #[test]
    fn a_leaf_hangs_at_its_hinge_and_turns_round_when_that_is_on_the_right() {
        let rule = json!({ "id": "leaf", "anchor": { "kinds": ["door-leaf"] }, "fit_width": [0.92, 0.96], "at": "bottom", "w": "middle",
            "replaces": { "kinds": ["door-leaf", "door-handle"] }, "margin_m": 0.02, "variants": ["leaf"], "swings": true });
        let t: Table = serde_json::from_value(json!({ "rules": [rule] })).expect("a rule");
        let basis = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        for (hinge, at, turned) in [(0.99, 1.0, false), (1.95, 1.94, true)] {
            let mut plan = Plan::empty();
            plan.add_box(&basis, PartArgs::new("door-leaf", "door", 1.0, 1.94, 3.02, 4.97, -0.52, -0.48).edge(0).meta(json!({ "aperture": "a", "leaf": 0, "hinge": { "s": hinge, "w": -0.5 } })));
            plan.add_box(&basis, PartArgs::new("door-handle", "metal", 1.8, 1.84, 3.9, 4.1, -0.48, -0.44).edge(0).meta(json!({ "close": "door" })));
            let (items, gone) = fit(&t, &|_| true, "stucco-row", "sf-building-1", &plan.parts);
            assert_eq!((items.len(), items[0].turned), (1, turned));
            assert!((items[0].s - at).abs() < 1e-9 && (items[0].w + 0.5).abs() < 1e-9 && (items[0].y - 3.02).abs() < 1e-9);
            assert_eq!(gone, [true, true]);
        }
    }

    #[test]
    fn a_doors_paint_leaves_its_lock_and_glass() {
        let rule = |on: serde_json::Value| -> Rule {
            serde_json::from_value(json!({ "id": "leaf", "anchor": { "kinds": ["door-leaf"] }, "at": "bottom", "w": "middle",
                "replaces": { "kinds": ["door-leaf"] }, "variants": ["leaf"], "paint_on": on })).expect("a rule")
        };
        let names = ["items/leaf/0/paint:wood", "items/leaf/1/hardware:brass", "glass:clear-glass"];
        assert_eq!(names.map(|n| rule(json!(["paint"])).paints_material(n)), [true, false, false]);
        assert_eq!(names.map(|n| rule(json!([])).paints_material(n)), [true; 3]);
    }

    #[test]
    fn a_step_is_laid_wall_to_wall_from_another_place_on_each() {
        let rule = json!({ "id": "steps", "anchor": { "kinds": ["stoop-step"] }, "at": "bottom", "w": "front", "replaces": { "parts": ["nosing"] },
            "margin_m": 0.05, "variants": ["step"], "run": { "kind": "step", "piece": [-1.3, 1.3] } });
        let t: Table = serde_json::from_value(json!({ "rules": [rule] })).expect("a rule");
        let basis = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let mut plan = Plan::empty();
        // the left wall stands at 0.35, 4 mm off the steps; the right end is open
        plan.add_box(&basis, PartArgs::new("recess", "recess", 0.23, 0.35, -0.2, 5.0, -4.0, 0.0).edge(0).meta(json!({})));
        for k in 0..3 {
            let (y, w) = (0.185 * f64::from(k + 1), -0.264 * f64::from(k));
            plan.add_box(&basis, PartArgs::new("stoop-step", "terrazzo", 0.354, 1.866, y - 0.185, y, -4.0, w).edge(0).meta(json!({})));
            plan.add_box(&basis, PartArgs::new("trim", "terrazzo", 0.354, 1.866, y - 0.035, y, w - 0.01, w + 0.02).edge(0).meta(json!({ "part": "nosing" })));
        }
        let (items, gone) = fit(&t, &|_| true, "stucco-row", "sf-building-1", &plan.parts);
        assert_eq!(items.len(), 3);
        let mut places = std::collections::BTreeSet::new();
        for (k, f) in items.iter().enumerate() {
            let cut = f.cut.expect("a cut piece");
            assert!((f.s + cut.lo - 0.34).abs() < 1e-9 && (f.s + cut.hi - 1.866).abs() < 1e-9, "{k}: from 1 cm inside the wall to the open end");
            assert!(cut.lo >= -1.3 - 1e-9 && cut.hi <= 1.3 + 1e-9);
            places.insert((cut.lo * 1e4) as i64);
        }
        assert_eq!(places.len(), 3, "no two steps from the same place");
        assert_eq!(gone, [false, false, true, false, true, false, true], "the boxes stay, their nosings go");
    }

    #[test]
    fn an_opening_out_of_range_or_an_item_not_loaded_keeps_the_boxes() {
        for (width, loaded) in [(2.8, true), (2.3, true), (2.55, false)] {
            let (items, gone) = fit(&table(), &|_| loaded, "stucco-row", "sf-building-1", &garage(width));
            assert!(items.is_empty() && gone.iter().all(|g| !g), "{width} {loaded}");
        }
    }

    #[test]
    fn a_buildings_id_alone_varies_its_fittings() {
        let t = table();
        let rule = &t.rules[0];
        assert_eq!(variety("sf-building-7", rule), variety("sf-building-7", rule));
        let all: Vec<_> = (0..40).map(|i| variety(&format!("sf-building-{i}"), rule)).collect();
        let paints: std::collections::BTreeSet<usize> = all.iter().map(|v| v.1).collect();
        assert_eq!(paints.len(), rule.paints.len());
        assert!(all.windows(2).all(|w| w[0].2 != w[1].2));
        assert!(all.iter().all(|v| v.2.abs() <= rule.tilt_deg.to_radians() && v.3 >= 0.0 && v.3 <= rule.drop_m));
    }

    /// The city, loaded once: the planner's records, a point on 37th Avenue on the plan, and
    /// every recorded address.
    fn city() -> &'static (crate::city::KitCity, [f64; 2], Vec<String>) {
        static C: std::sync::OnceLock<(crate::city::KitCity, [f64; 2], Vec<String>)> = std::sync::OnceLock::new();
        C.get_or_init(|| {
            let (city, kc) = crate::city::KitCity::load(&crate::repo_root().expect("repo root")).expect("city");
            let (x, z) = eo_data::roof_colours::PlanFrame::from_meta(&city.meta).to_plan(-122.495712, 37.752461);
            (kc, eo_data::groundscale::plan([x, z]), city.buildings.iter().map(|b| b.tags.addr.clone()).collect())
        })
    }

    const NEW_RULES: [&str; 7] = ["stair-rail", "level-rail", "rail-post", "parapet-coping", "downpipe", "gable-vent", "number-plate"];

    /// Kit buildings, those near 37th Avenue first, until every rule named has fitted `want` of
    /// them: (rule id -> building, its parts, its items, the replaced mask).
    type Hit = (usize, Vec<Part>, Vec<Fitted>, Vec<bool>);

    fn planned_fits(ids: &[&str], want: usize) -> std::collections::BTreeMap<String, Vec<Hit>> {
        let (kc, [cx, cz], _) = city();
        let t = table();
        let far = |i: usize| kc.records[i].polygon.first().map_or(f64::INFINITY, |p| (p.x - *cx).hypot(p.z - *cz));
        let mut order: Vec<usize> = (0..kc.records.len()).filter(|i| !kc.excluded.contains(i)).collect();
        order.sort_by(|&a, &b| far(a).total_cmp(&far(b)));
        let mut hits: std::collections::BTreeMap<String, Vec<Hit>> = Default::default();
        for i in order.into_iter().take(8000) {
            if ids.iter().all(|id| hits.get(*id).is_some_and(|h| h.len() >= want)) {
                break;
            }
            let Some(p) = crate::pipeline::plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
            let (items, gone) = fit(&t, &|_| true, p.classified.archetype, &p.plan.id, &p.plan.parts);
            for id in ids {
                let h = hits.entry(id.to_string()).or_default();
                if h.len() < want && items.iter().any(|f| t.rules[f.rule].id == *id) {
                    h.push((i, p.plan.parts.clone(), items.clone(), gone.clone()));
                }
            }
        }
        hits
    }

    #[test]
    fn each_new_rule_fits_a_planned_front_and_takes_its_boxes() {
        assert!(!enabled(), "the switch is off unless asked");
        let t = table();
        let hits = planned_fits(&NEW_RULES, 1);
        for id in NEW_RULES {
            let (_, parts, items, gone) = hits.get(id).and_then(|h| h.first()).unwrap_or_else(|| panic!("no planned front takes {id}"));
            let k = t.rules.iter().position(|r| r.id == id).expect("the rule");
            assert!(items.iter().any(|f| f.rule == k));
            let boxes = parts.iter().zip(gone).filter(|(p, g)| **g && t.rules[k].replaces.takes(p)).count();
            assert!(boxes > 0, "{id} replaced nothing");
        }
    }

    /// Along the avenue a made door takes the whole of the box door: its leaf, panels, lites and lock.
    #[test]
    fn a_made_front_door_leaves_nothing_of_the_box_door() {
        let _flags = crate::house_plans::tests::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::archetypes::stucco_row::{open_bay_windows, set_open_bay_windows};
        /// Puts the switch back, also when a check below fails.
        struct Before(bool);
        impl Drop for Before {
            fn drop(&mut self) {
                set_open_bay_windows(self.0);
            }
        }
        let _before = Before(open_bay_windows());
        set_open_bay_windows(true); // as with `--enterable-houses`, on in play
        let t = table();
        let rule = |id: &str| t.rules.iter().position(|r| r.id == id).expect("the rule");
        let (door, casing, steps) = (rule("front-door"), rule("front-door-casing"), rule("front-steps"));
        const DOOR: [&str; 11] =
            ["door-panel", "door-lite", "lite-bar", "plank-joint", "ledger", "grille-frame", "grille-bar", "escutcheon", "lever", "lever-neck", "mail-slot"];
        let (mut doors, mut cased, mut stepped) = (0, 0, 0);
        let mut made = std::collections::BTreeSet::new();
        for (i, parts, items, gone) in &planned_fits(&["front-door"], 60)["front-door"] {
            for f in items.iter().filter(|f| f.rule == door) {
                doors += 1;
                made.insert(f.variant);
                let leaf = parts.iter().filter(|p| p.kind == "door-leaf" && p.basis == f.basis).min_by(|a, b| {
                    let off = |p: &Part| ((p.s0 + p.s1) / 2.0 - f.s).abs() + (p.y0 - f.y).abs();
                    off(a).total_cmp(&off(b))
                });
                let leaf = leaf.expect("the leaf it stands for");
                for (p, g) in parts.iter().zip(gone).filter(|(p, _)| p.edge == leaf.edge) {
                    let (s, y) = ((p.s0 + p.s1) / 2.0, (p.y0 + p.y1) / 2.0);
                    let on = s > leaf.s0 && s < leaf.s1 && y > leaf.y0 && y < leaf.y1 && (p.w0 - leaf.w1).abs() < 0.08;
                    let own = p.kind == "door-leaf" || p.meta.s("part").is_some_and(|k| DOOR.contains(&k));
                    assert!(*g || !(on && own), "building {i}: {} {:?} stays on the made door", p.kind, p.meta.s("part"));
                }
            }
            for f in items.iter().filter(|f| f.rule == casing) {
                cased += 1;
                let left = parts.iter().zip(gone).filter(|(p, g)| !**g && p.basis == f.basis && p.meta.s("part") == Some("door-casing")).count();
                assert_eq!(left, 0, "building {i}: the kit's casing stands in the made one");
            }
            stepped += usize::from(items.iter().any(|f| f.rule == steps));
        }
        println!("made front doors: {doors}, with a casing {cased}, with made steps {stepped}");
        assert!(doors >= 60 && made.len() == 2 && cased > 0 && stepped > 0, "{doors} {made:?} {cased} {stepped}");
    }

    /// A plate the kit hangs 9 cm from an opening's edge, on a wall that ends there.
    #[test]
    fn an_item_moves_onto_the_wall_or_stays_off_a_wall_too_short_for_it() {
        let front = |wall_end: f64, pipe: Option<f64>| {
            let mut plan = Plan::empty();
            let basis = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
            plan.add_box(&basis, PartArgs::new("wall", "wall", 1.87, wall_end, 0.0, 3.0, -0.28, 0.0).edge(0));
            plan.add_box(&basis, PartArgs::new("fixture", "frame", 1.84, 2.08, 1.93, 2.07, -0.005, 0.012).edge(0).meta(json!({ "part": "number-plate" })));
            if let Some(s) = pipe {
                plan.add_box(&basis, PartArgs::new("trim", "metal", s - 0.04, s + 0.04, 0.0, 3.0, 0.0, 0.09).edge(0));
            }
            plan.parts
        };
        let plate = |parts: &[Part]| {
            let (items, gone) = fit(&table(), &|_| true, "stucco-row", "sf-building-1", parts);
            assert!(gone[1], "the kit's box goes either way");
            items.first().map(|f| (f.s * 1e3).round() / 1e3)
        };
        assert_eq!(plate(&front(3.3, None)), Some(2.035), "onto the wall, 4 cm from its corner");
        assert_eq!(plate(&front(3.3, Some(2.5))), Some(2.035), "a pipe farther along is not in the way");
        assert_eq!(plate(&front(3.3, Some(2.1))), Some(2.305), "past a pipe that is");
        assert_eq!(plate(&front(2.15, None)), None, "no room for it");
    }

    /// Along the avenue every number plate hangs on a wall for its whole width.
    #[test]
    fn no_number_plate_hangs_past_the_end_of_a_wall() {
        let t = table();
        let k = t.rules.iter().position(|r| r.id == "number-plate").expect("the rule");
        let clear = t.rules[k].clear_m.expect("the wall it needs");
        let (mut hung, mut moved) = (0, 0);
        for (_, parts, items, _) in &planned_fits(&["number-plate"], 60)["number-plate"] {
            for f in items.iter().filter(|f| f.rule == k) {
                let anchor = parts.iter().filter(|p| p.meta.s("part") == Some("number-plate") && p.basis == f.basis).min_by(|a, b| {
                    let off = |p: &Part| ((p.s0 + p.s1) / 2.0 - f.s).abs() + ((p.y0 + p.y1) / 2.0 - f.y).abs();
                    off(a).total_cmp(&off(b))
                });
                let anchor = anchor.expect("the box it stands for");
                hung += 1;
                moved += usize::from(((anchor.s0 + anchor.s1) / 2.0 - f.s).abs() > 1e-6);
                let walls: Vec<&Part> = parts.iter().filter(|p| p.edge == anchor.edge && p.kind == "wall" && p.w1.abs() < 0.01 && p.y0 < f.y && p.y1 > f.y).collect();
                for s in [f.s - clear + 1e-6, f.s, f.s + clear - 1e-6] {
                    assert!(walls.is_empty() || walls.iter().any(|w| w.s0 <= s + 0.003 && w.s1 >= s - 0.003), "a plate at {:.2} past the wall", f.s);
                }
            }
        }
        println!("number plates: {hung} hung, {moved} of them moved onto their wall");
        assert!(hung >= 60 && moved > 0, "{hung} {moved}");
    }

    #[test]
    fn a_runs_pieces_cover_it_at_true_size() {
        for piece in [[-0.524, 0.524], [-0.5, 0.5], [-1.13, 0.985]] {
            for (i, from_end) in (1..900).flat_map(|i| [(i, false), (i, true)]) {
                let length = f64::from(i) * 0.0173;
                let mut spans: Vec<[f64; 2]> = lay(length, piece, from_end)
                    .iter()
                    .map(|&(r, lo, hi)| {
                        assert!(lo >= piece[0] - 1e-9 && hi <= piece[1] + 1e-9 && hi > lo);
                        [r + lo, r + hi]
                    })
                    .collect();
                spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
                assert!(spans[0][0].abs() <= 0.002 && (spans[spans.len() - 1][1] - length).abs() <= 0.002);
                assert!(spans.windows(2).all(|w| (w[1][0] - w[0][1]).abs() <= 0.002));
            }
        }
    }

    #[test]
    fn a_planned_coping_and_pipe_are_covered_end_to_end() {
        let t = table();
        let hits = planned_fits(&["parapet-coping", "downpipe"], 3);
        for (id, runs) in &hits {
            let k = t.rules.iter().position(|r| &r.id == id).expect("the rule");
            for (_, parts, items, gone) in runs {
                for (p, g) in parts.iter().zip(gone) {
                    let up = t.rules[k].run.as_ref().is_some_and(|r| r.kind == RunKind::Pipe);
                    if !(*g && t.rules[k].anchor.takes(p) && (up || matches!(p.shape, Shape::Profile(_)))) {
                        continue;
                    }
                    let [a, b] = if up { [p.y0, p.y1] } else { [p.s0, p.s1] };
                    let mut spans: Vec<[f64; 2]> = items
                        .iter()
                        .filter(|f| f.rule == k && f.basis == p.basis && if up { (f.s - (p.s0 + p.s1) / 2.0).abs() < 1e-9 } else { (f.y - p.y0).abs() < 0.1 })
                        .filter_map(|f| f.cut.map(|c| if up { [f.y + c.lo, f.y + c.hi] } else { [f.s + c.lo, f.s + c.hi] }))
                        .filter(|s| s[0] >= a - 0.002 && s[1] <= b + 0.002)
                        .collect();
                    spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
                    assert!(!spans.is_empty(), "{id}: an anchor without pieces");
                    assert!((spans[0][0] - a).abs() <= 0.002 && (spans[spans.len() - 1][1] - b).abs() <= 0.002, "{id}: {spans:?} of {a} {b}");
                    assert!(spans.windows(2).all(|w| (w[1][0] - w[0][1]).abs() <= 0.002), "{id}: {spans:?}");
                }
            }
        }
    }

    #[test]
    fn no_house_number_drawn_is_a_recorded_address() {
        let ranges: Vec<[u32; 2]> = table().rules.iter().filter_map(|r| r.digits.as_ref()).map(|d| d.numbers).collect();
        assert!(!ranges.is_empty());
        for addr in &city().2 {
            for n in addr.split(|c: char| !c.is_ascii_digit()).filter_map(|t| t.parse::<u32>().ok()) {
                assert!(ranges.iter().all(|[lo, hi]| n < *lo || n > *hi), "{addr} holds a number that can be drawn");
            }
        }
    }

    #[test]
    fn the_new_rules_leave_the_old_ones_answers_alone() {
        let all = table();
        let old = Table { rules: all.rules.iter().filter(|r| !NEW_RULES.contains(&r.id.as_str())).cloned().collect() };
        let parts = garage(2.55);
        let a = fit(&all, &|_| true, "stucco-row", "sf-building-1", &parts);
        let b = fit(&old, &|_| true, "stucco-row", "sf-building-1", &parts);
        assert_eq!(format!("{:?}", a.0), format!("{:?}", b.0));
        assert_eq!(a.1, b.1);
    }
}
