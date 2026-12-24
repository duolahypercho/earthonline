//! `--one-foot-dirt`: the dirt at the foot of a wall, once, as photographed walls wear it.
//!
//! Four effects soil a kit wall's foot today, each with a height of its own: the weathering graph's
//! soot and base soil, the age model's splash and moss, the decals' plinth and the facade's splash
//! zone. Together they made 74 to 99 % of the darkening there, a black, flame-shaped band up to a
//! metre high. On 25 photographed walls (20 photographs, 23 walls in San Francisco; 8 of painted
//! stucco, 3 of painted boards, 6 of brick, 6 of concrete, 2 of one stone building) the dirt is a
//! thin film: about a third of the light gone at the pavement, half of that at 10 cm (4 to 17 cm from
//! wall to wall), next to nothing at 40 cm, and a quarter of the walls clean. Stucco, boards, brick and
//! concrete agree within what such a reading holds (0.15), so they share one film.
//!
//! With the switch the finishes that were measured take that one film (facade_age.wgsl `foot_dirt`)
//! and none of the others: render, painted boards, trim and doors, brick, concrete (`foot_measured`;
//! of the trim and the bare concrete hardly a photograph of their own stands behind it). Cut stone,
//! glazed tile and metal keep the four.
//! It names no building and no place.
//!
//! A band a hand high needs the pavement's own height. The ambient plane's ground is the survey's
//! bare elevation on an 8 m grid, 0.4 to 0.65 m off at the walls that were checked, so the worker
//! that loads a near tile reads the drawn pavement before each front (`PavementLine`) and the
//! building's opaque objects carry it in `far_first_index`, a word no kit role reads. Where the
//! pavement is no line (a step, a stair, more than 12 % of slope) there is no foot dirt, and none on
//! the walls 5 m and more behind the front, whose ground the line does not know.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--one-foot-dirt", "--no-one-foot-dirt"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The switch, or the lab's toggle `one_foot_dirt` in a running engine.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    crate::lab::toggle_bool("one_foot_dirt", on())
}

/// Whether near tiles are loaded with their pavement lines: with the switch, and in a lab, whose
/// toggle only changes the shader. Tiles already loaded keep what they came with.
pub(crate) fn lines_wanted() -> bool {
    on() || crate::lab::enabled()
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The steepest pavement, along the front, that is still drawn with a foot of dirt.
pub const STEEPEST: f64 = 0.12;
/// How far a probe may lie off the line (m): half the lowest foot of dirt. A step does not pass.
pub const WORST_FIT_M: f64 = 0.025;
/// `far_first_index`, from the top: bit 31 set, 10 bits of height over the floor, 8 of slope along
/// the front, 8 of the way it looks (256 to the turn), 5 of where it stands (the share of the box's
/// half depth that way). facade_age.wgsl `foot_over` reads it with the same steps.
const VALID: u32 = 1 << 31;
/// The height's step (m) and its zero: a pavement within 2 m of the building's floor.
pub const RISE_M: f64 = 0.004;
pub const RISE_ZERO: f64 = 511.0;
/// The slope's step (m/m) and its zero.
pub const SLOPE: f64 = 0.001;
pub const SLOPE_ZERO: f64 = 127.0;

/// The drawn pavement along a building's street front: its height where the front's middle meets
/// it, how it rises along the front, which way the front looks and how far the box reaches past it.
/// Across the front it is level, so it says nothing of the ground beside or behind the house.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PavementLine {
    /// On the front's wall, in plan.
    pub at: [f64; 2],
    pub y: f64,
    /// Rise per metre along `[-n.z, n.x]`.
    pub slope: f64,
    /// Out of the wall, in plan.
    pub n: [f64; 2],
    /// How far the farthest probe lies off it (m).
    pub worst: f64,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let k = v.len() / 2;
    if v.len() % 2 == 1 { v[k] } else { (v[k - 1] + v[k]) / 2.0 }
}

/// The pavement is read this often along a front (m): a doorstep does not fit between two probes.
const PROBE_EVERY_M: f64 = 0.75;

impl PavementLine {
    /// The line on the drawn pavement before a front, read as far from the wall as the floor's own
    /// probes. Those stand nine to a front whatever its length, so on a long one they pass over a step.
    pub fn before(front: &eo_street::grounding::FrontEdge, streets: &eo_street::StreetWorld) -> Option<Self> {
        let count = ((front.length / PROBE_EVERY_M).ceil() as usize).clamp(5, 120);
        let probes: Vec<_> = (0..count)
            .map(|i| {
                let s = front.length * (0.03 + 0.94 * i as f64 / (count - 1) as f64);
                let p = [0, 1].map(|k| front.start[k] + front.u[k] * s + front.n[k] * streets.o.walk_probe_m);
                (p, streets.surface_at(p[0], p[1], Some(front.n)))
            })
            .collect();
        Self::through(front, &probes)
    }

    /// The line through probes before a front: the median slope between two of them and the median
    /// height, so one odd probe does not tilt it.
    pub fn through(front: &eo_street::grounding::FrontEdge, probes: &[([f64; 2], f64)]) -> Option<Self> {
        let n = front.n;
        let along = |p: [f64; 2]| (p[0] - front.start[0]) * -n[1] + (p[1] - front.start[1]) * n[0];
        let pts: Vec<(f64, f64)> = probes.iter().map(|p| (along(p.0), p.1)).collect();
        if pts.len() < 3 || pts.iter().any(|p| !p.1.is_finite()) || (pts[0].0 - pts[pts.len() - 1].0).abs() < 0.5 {
            return None;
        }
        let slope = median(pts.iter().enumerate().flat_map(|(i, a)| pts[i + 1..].iter().map(move |b| (b.1 - a.1) / (b.0 - a.0))).collect());
        let y = median(pts.iter().map(|p| p.1 - slope * p.0).collect());
        let worst = pts.iter().map(|p| (p.1 - slope * p.0 - y).abs()).fold(0.0, f64::max);
        Some(Self { at: front.start, y, slope, n, worst })
    }

    pub fn height(&self, x: f64, z: f64) -> f64 {
        self.y + self.slope * ((x - self.at[0]) * -self.n[1] + (z - self.at[1]) * self.n[0])
    }

    /// Whether a foot of dirt may stand on it: a pavement without a step or a stair.
    pub fn even(&self) -> bool {
        self.worst <= WORST_FIT_M && self.slope.abs() <= STEEPEST
    }

    /// The line for an object of the box `min`..`max` over the floor `floor_y`; 0: none.
    pub fn word(&self, min: [f32; 3], max: [f32; 3], floor_y: f32) -> u32 {
        if !self.even() {
            return 0;
        }
        let mid = |k: usize| (f64::from(min[k]) + f64::from(max[k])) * 0.5;
        let half = |k: usize| (f64::from(max[k]) - f64::from(min[k])) * 0.5;
        let deep = self.n[0].abs() * half(0) + self.n[1].abs() * half(2);
        let out = (self.at[0] - mid(0)) * self.n[0] + (self.at[1] - mid(2)) * self.n[1];
        let stands = out / deep.max(0.1);
        let slope = (self.slope / SLOPE).round();
        let turn = (self.n[1].atan2(self.n[0]) / std::f64::consts::TAU * 256.0).round().rem_euclid(256.0);
        // The shader reckons from the box's middle along the rounded direction, so on a deep building
        // the front lies beside its own middle there: the height is the one that is right at the front.
        let (sin, cos) = (turn / 256.0 * std::f64::consts::TAU).sin_cos();
        let beside = out * (self.n[0] * -sin + self.n[1] * cos);
        let front = self.height(mid(0) + self.n[0] * out, mid(2) + self.n[1] * out);
        let rise = ((front - beside * slope * SLOPE - f64::from(floor_y)) / RISE_M).round() + RISE_ZERO;
        // (a pavement 2 m off the floor belongs to another street, a front behind the middle to a court)
        if !(0.0..1024.0).contains(&rise) || !(0.0..=1.05).contains(&stands) {
            return 0;
        }
        VALID | (rise as u32) << 21 | ((slope + SLOPE_ZERO) as u32) << 13 | (turn as u32) << 5 | (stands.min(1.0) * 31.0).round() as u32
    }
}

/// The word of every building of a near pack, in its order (`PackBuilding`).
pub(crate) fn words(ctx: &crate::kit::CookContext, pack: &crate::kit::Pack) -> Vec<u32> {
    let Some(streets) = &ctx.set.streets else { return vec![] };
    pack.buildings
        .iter()
        .map(|b| {
            crate::kit::kit_front(&ctx.city, b.building)
                .and_then(|front| PavementLine::before(&front, streets))
                .map_or(0, |line| line.word(b.min, b.max, b.age[2]))
        })
        .collect()
}

#[cfg(test)]
#[path = "foot_dirt_tests.rs"]
mod tests;
