//! A station's street wells as built (stage 3 of the subway plan). The seven
//! street-entrance references (Wikimedia Commons, 2019 and 2026; look targets
//! only, `subway-evidence/refs/streets`) show one design at every Embarcadero
//! entrance, and OSM maps the retaining wall round one of them (way 128479073,
//! the Drumm Street well: its sides 3.68 m apart centre to centre, its far end
//! rounded):
//!
//! * **Plan.** A stadium in the sidewalk: straight sides from the open end to
//!   a semicircular far end, down the middle of the mapped escalator way. The
//!   well is open to the sky as far as the way's outdoor part runs (OSM's
//!   `level=-1;0` way; it maps the rest, under the sidewalk, as an indoor
//!   way); the flight runs on under a portal head into the covered part.
//! * **Width.** One escalator (its nominal width, `escalatorWidth`, between
//!   its balustrades) beside one stair (`publicStairMinWidth`): 3.4 m clear,
//!   which with the walls is the mapped wall's 3.7 m.
//! * **The flight.** Looking down, the escalator on the left: brushed
//!   stainless balustrades under black handrails that turn round its newels,
//!   cast steps edged in yellow, `escalatorFlatSteps` flat steps and a floor
//!   plate at either end. The stair on the right: concrete treads with a
//!   yellow nosing each, a handrail on the wall and one on posts beside the
//!   escalator (`stairHandrailHeight`). Both at the cited 30 degrees, from a
//!   concrete landing at the open end.
//! * **The walls**: cast concrete in form panels, stained under each joint and
//!   grimed along the steps; at the far end a curved portal head carrying a
//!   band of circle reliefs (the station's own motif, refs 3 and 10), the
//!   flight running on under it.
//! * **At the street**: a granite coping round the sides and the far end,
//!   carrying a dark bronze railing of vertical bars; stainless posts at the
//!   open end with the folding gates folded back along the railing, and a
//!   stainless post at the head of the divider.
//! * **Light.** Every surface under the street takes the sky it sees through
//!   the opening (access_sky.rs: the opening a sky portal, the roof slab over
//!   the covered part an occluder, the wells' inter-reflection and the
//!   station's own light as the fill); the sun comes in through the shadow
//!   cascades, which the walls and the covered part's soffit cast
//!   (`--no-well-daylight`: no sky bake, the wells lit as open ground).

use crate::access::{B, Conveyor};
use crate::access_sky::{ELECTRIC_SHARE, Portal, Prism, irc};
use crate::geometry::{MeshArrays, Rgb, V3};
use crate::subway::Dimensions;
use anyhow::{Result, ensure};
use std::f64::consts::PI;

/// Each escalator balustrade and its cladding, m (INFERRED: a 48-inch escalator's truss is about 1.6 m across its
/// cladding; the references show the balustrades a hand's breadth thick standing against the well wall).
const ESC_CLAD_M: f64 = 0.2;
/// Between the escalator's cladding and the stair, m (INFERRED: the references show the stair's left handrail posts
/// standing in a narrow gap beside the balustrade).
const GAP_M: f64 = 0.1;
/// The retaining wall, m (INFERRED: the mapped wall's 3.68 m centre to centre less the 3.4 m clear).
pub const WALL_M: f64 = 0.3;
/// The concrete landing from the open end to the escalator's floor plate, m (INFERRED from the references).
const MOUTH_M: f64 = 0.6;
/// An escalator's floor plate and comb at a landing, m (INFERRED: the references' stainless plates, about a pace).
const PLATE_M: f64 = 1.0;
/// An escalator step's depth, m (INFERRED: the 400 mm step of the trade; with 30 degrees its rise 0.231 m).
const ESC_STEP_M: f64 = 0.4;
/// A stair's riser, m (INFERRED: 6.5 in, within the code's 4 to 7 in; at 30 degrees the tread 0.286 m).
const STAIR_RISER_M: f64 = 0.165;
/// An escalator's handrail over its step noses, and its newels' radius, m (INFERRED: the trade's 0.9 to 1.1 m; the
/// references' rounded newel ends).
const BALUSTRADE_H: f64 = 0.95;
const NEWEL_R: f64 = 0.42;
/// The granite coping over the wall: its height over the sidewalk and its width, m (INFERRED from the references:
/// about two brick courses high, a little wider than the wall).
const COPING_H: f64 = 0.3;
const COPING_W: f64 = 0.4;
/// The street railing: its height over the sidewalk, its bars' pitch, its posts' (INFERRED from the references:
/// about waist-and-a-half high, bars about a hand apart).
const RAIL_H: f64 = 1.1;
const RAIL_BAR_M: f64 = 0.12;
const RAIL_POST_M: f64 = 1.8;
/// Each folding gate at the open end, folded back along the railing, m (INFERRED from the references).
const GATE_M: f64 = 1.0;
/// The portal head's band of circle reliefs: pitch and radius, m (INFERRED from the Main Street reference).
const FRIEZE_PITCH_M: f64 = 0.34;
const FRIEZE_R: f64 = 0.11;
/// The portal head's least depth under the street, m (INFERRED: its slab and the coping's footing).
const HEAD_MIN_M: f64 = 0.5;
/// The drawn arcs' segments (a half circle).
const ARC_SEGS: usize = 16;
/// The cut ring's cross-sections round the far end (a quarter circle each side).
const CUT_SECTIONS: usize = 6;

const WALL: Rgb = [0.60, 0.55, 0.46];
const WALL_DIRT: Rgb = [0.36, 0.33, 0.29];
const FLOOR: Rgb = [0.46, 0.45, 0.43];
const GRANITE: Rgb = [0.62, 0.61, 0.58];
const STEEL: Rgb = [0.66, 0.67, 0.69];
const STEEL_DARK: Rgb = [0.34, 0.35, 0.38];
const ALU: Rgb = [0.36, 0.37, 0.39];
const ALU_DARK: Rgb = [0.18, 0.19, 0.21];
const BRONZE: Rgb = [0.16, 0.12, 0.09];
const RUBBER: Rgb = [0.028, 0.028, 0.030];
const YELLOW: Rgb = [0.82, 0.62, 0.06];

/// One street well: its frame and its lengths along the run from the open end (game metres; the plan is
/// scaled, the escalator, the stair and the walls are not).
#[derive(Clone, Debug)]
pub struct Well {
    /// The open end's middle (the mapped way's street end), its run (unit, down the flight) and its right.
    pub p: [f64; 2],
    pub u: [f64; 2],
    pub r: [f64; 2],
    /// The street at the open end; the concourse; the portal head's and the covered part's soffit.
    pub top_y: f64,
    pub floor_y: f64,
    pub head_y: f64,
    /// Half the clear width.
    pub half: f64,
    /// To the far end of the open well (the mapped outdoor way's length).
    pub open: f64,
    /// The incline's top and foot; the bottom landing's end.
    pub s_top: f64,
    pub s_foot: f64,
    pub s_end: f64,
    esc_w: f64,
    tan: f64,
    /// `ceilingClearLocalMin`: under the portal head; `ceilingClearMin`: where the covered run meets the concourse.
    clear: f64,
    clear_min: f64,
    handrail: f64,
}

impl Well {
    /// The well over the mapped way from `p` (its street end) to `q` (where it goes under the sidewalk).
    pub fn new(p: [f64; 2], q: [f64; 2], top_y: f64, floor_y: f64, head_y: f64, dims: &Dimensions) -> Result<Self> {
        let d = [q[0] - p[0], q[1] - p[1]];
        let open = d[0].hypot(d[1]);
        ensure!(open > 4.0, "a street well {open:.1} m long");
        let u = [d[0] / open, d[1] / open];
        let (esc_w, stair_w) = (dims.get("escalatorWidth")?, dims.get("publicStairMinWidth")?);
        let half = (esc_w + 2.0 * ESC_CLAD_M + GAP_M + stair_w) * 0.5;
        let tan = dims.get("escalatorSlopeDeg")?.to_radians().tan();
        let flat = dims.get("escalatorFlatSteps")? * ESC_STEP_M;
        let s_top = MOUTH_M + PLATE_M + flat;
        let s_foot = s_top + (top_y - floor_y) / tan;
        let s_end = s_foot + flat + PLATE_M;
        Ok(Self { p, u, r: [-u[1], u[0]], top_y, floor_y, head_y: head_y.min(top_y - 1.0), half, open, s_top, s_foot, s_end, esc_w, tan, handrail: dims.get("stairHandrailHeight")?, clear: dims.get("ceilingClearLocalMin")?, clear_min: dims.get("ceilingClearMin")? })
    }

    /// The plan point `s` along the run and `x` to the right.
    pub fn xz(&self, s: f64, x: f64) -> [f64; 2] {
        [self.p[0] + self.u[0] * s + self.r[0] * x, self.p[1] + self.u[1] * s + self.r[1] * x]
    }

    fn at(&self, s: f64, x: f64, y: f64) -> V3 {
        let q = self.xz(s, x);
        [q[0], y, q[1]]
    }

    /// A plan point's (s along the run, x to the right).
    pub fn local(&self, q: [f64; 2]) -> (f64, f64) {
        let d = [q[0] - self.p[0], q[1] - self.p[1]];
        (d[0] * self.u[0] + d[1] * self.u[1], d[0] * self.r[0] + d[1] * self.r[1])
    }

    /// The walking line's height at `s`: the landing, the 30-degree incline, the bottom landing.
    pub fn flight_y(&self, s: f64) -> f64 {
        (self.top_y - (s - self.s_top).max(0.0) * self.tan).max(self.floor_y)
    }

    /// The portal head's and the soffit's underside at `s`: the station's roof, or higher where the flight under
    /// it is still high (`ceilingClearLocalMin` over it, as at a beam), never within `HEAD_MIN_M` of the street.
    pub fn head_at(&self, s: f64) -> f64 {
        (self.flight_y(s) + self.clear).min(self.top_y - HEAD_MIN_M).max(self.head_y)
    }

    /// The walk's line (the ramp the deck walks and guards): open end, incline top, incline foot, landing end.
    pub fn line(&self) -> Vec<V3> {
        [0.0, self.s_top, self.s_foot, self.s_end].iter().map(|s| self.at(*s, 0.0, self.flight_y(*s))).collect()
    }

    /// The clear width.
    pub fn width(&self) -> f64 {
        2.0 * self.half
    }

    /// The far end's centre along the run (the open well's semicircle about it).
    pub fn arc_s(&self) -> f64 {
        self.open - self.half
    }

    /// The street opening: the stadium out to the walls' outer faces, as cross-sections (corner k and n-1-k one
    /// section's two ends: eo-street `set_ground_openings`), from the open end to the far end.
    pub fn ring(&self) -> Vec<[f64; 2]> {
        let rr = self.half + WALL_M;
        let mut sections = vec![(0.0, rr), (self.arc_s(), rr)];
        for k in 1..=CUT_SECTIONS {
            // up to 85 degrees: a section's ends apart (the last sliver under the coping)
            let a = k as f64 / CUT_SECTIONS as f64 * 85f64.to_radians();
            sections.push((self.arc_s() + rr * a.sin(), rr * a.cos()));
        }
        let left = sections.iter().map(|(s, w)| self.xz(*s, -w));
        let right: Vec<[f64; 2]> = sections.iter().rev().map(|(s, w)| self.xz(*s, *w)).collect();
        left.chain(right).collect()
    }

    /// The covered run's plan: from the far end's start to past the landing at the foot, out to the walls.
    pub fn covered_ring(&self) -> Vec<[f64; 2]> {
        let e = self.half + WALL_M;
        vec![self.xz(self.arc_s(), -e), self.xz(self.s_end + 0.5, -e), self.xz(self.s_end + 0.5, e), self.xz(self.arc_s(), e)]
    }

    /// The well's body along the run: past the flight's foot or the far end, whichever is further, by half a metre
    /// (where its soffit and bulkhead meet the concourse's ceiling).
    pub fn s_body(&self) -> f64 {
        self.s_foot.max(self.open) + 0.5
    }

    /// Whether a plan point lies over the well's body (the open well and the covered flight, `s_body`, out to the
    /// walls' outer faces): no concourse floor or ceiling there.
    pub fn over_flight(&self, q: [f64; 2]) -> bool {
        let (s, x) = self.local(q);
        (-0.25..=self.s_body()).contains(&s) && x.abs() <= self.half + WALL_M
    }

    /// The open well's horizontal cross-sections at the street, (s, half-width): the straight part's ends, then
    /// round the far end.
    fn sky_sections(&self) -> Vec<(f64, f64)> {
        let mut v = vec![(0.0, self.half), (self.arc_s(), self.half)];
        for k in 1..=8 {
            let a = k as f64 / 8.0 * 88f64.to_radians();
            v.push((self.arc_s() + self.half * a.sin(), self.half * a.cos()));
        }
        v
    }

    /// The opening as sky portals at the street (access_sky.rs): the straight part, then slices round the far end.
    pub fn portals(&self) -> Vec<Portal> {
        let y = self.top_y;
        self.sky_sections().windows(2).map(|w| [self.at(w[0].0, -w[0].1, y), self.at(w[1].0, -w[1].1, y), self.at(w[1].0, w[1].1, y), self.at(w[0].0, w[0].1, y)]).collect()
    }

    /// What hides the sky from the covered part: the roof slab over it, and round the far end's corners.
    pub fn occluders(&self) -> Vec<Prism> {
        let (h, c) = (self.half, self.arc_s());
        let (y0, y1) = (self.head_y, self.top_y + 0.05);
        let yc = self.head_at(c + h * 0.5);
        let e = self.half + WALL_M + 0.5;
        let mut out = vec![Prism { ring: vec![self.xz(self.open, -e), self.xz(self.s_end + 3.0, -e), self.xz(self.s_end + 3.0, e), self.xz(self.open, e)], y0, y1 }];
        for side in [-1.0, 1.0] {
            let m = (c + h * 45f64.to_radians().sin(), side * h * 45f64.to_radians().cos());
            out.push(Prism { ring: vec![self.xz(c, side * e), self.xz(self.open, side * e), self.xz(m.0, m.1)], y0: yc, y1 });
            out.push(Prism { ring: vec![self.xz(m.0, m.1), self.xz(self.open, side * e), self.xz(self.open, 0.0)], y0: yc, y1 });
        }
        out
    }

    /// The BRE split-flux fill of the well (access_sky.rs `irc`): the opening's area over every surface the
    /// open well and its covered flight close round, at the references' reflectances (INFERRED: buff concrete
    /// walls 0.40, the steps and plates 0.30).
    pub fn fill(&self) -> f64 {
        let sec = self.sky_sections();
        let window: f64 = sec.windows(2).map(|w| (w[1].0 - w[0].0) * (w[0].1 + w[1].1)).sum();
        let n = 40;
        let walls: f64 = (0..n).map(|i| (i as f64 + 0.5) / n as f64 * self.s_end).map(|s| 2.0 * (if s < self.arc_s() { self.top_y } else { self.head_y } - self.flight_y(s)).max(0.0) * self.s_end / n as f64).sum();
        let floor = self.width() * self.s_end;
        let (wall_r, floor_r) = (0.40, 0.30);
        let total = walls + floor + window;
        let r_mean = (walls * wall_r + floor * floor_r) / total;
        irc(window, total, r_mean, (walls * wall_r + floor * floor_r) / (walls + floor), wall_r) + ELECTRIC_SHARE
    }

    /// The well as built (see the module's notes): the surfaces under the street as interior parts (`B::mi`, the
    /// sky bake's), the coping, railing, posts and gates at the street as outside ones; `sy` the street's height.
    pub(crate) fn draw(&self, b: &mut B, sy: &dyn Fn([f64; 2]) -> f64) {
        self.draw_walls(b, sy);
        self.draw_escalator(b);
        self.draw_stair(b);
        self.draw_street(b, sy);
    }

    /// The escalator's belt (access.rs `Conveyor`): between its combs, at `speed` along the incline (negative:
    /// up the run, toward the street).
    pub fn conveyor(&self, speed: f64) -> Conveyor {
        let (_, xs0, xs1, _) = self.esc_x();
        Conveyor {
            p: self.p,
            u: self.u,
            x: (xs0 + xs1) * 0.5,
            half: self.esc_w * 0.5,
            s0: MOUTH_M + PLATE_M,
            s1: self.s_end - PLATE_M,
            s_top: self.s_top,
            s_foot: self.s_foot,
            top_y: self.top_y,
            floor_y: self.floor_y,
            tan: self.tan,
            pitch: ESC_STEP_M,
            speed,
        }
    }

    /// The collision the walk's side guards leave out: the divider between the escalator and the stair, and the
    /// street railing round the sides and the far end.
    pub(crate) fn guard(&self, b: &mut B, sy: &dyn Fn([f64; 2]) -> f64, guard_m: f64) {
        let x = self.divider_x();
        let mut prev: Option<V3> = None;
        for s in [MOUTH_M, self.s_top, self.s_foot, self.s_end - PLATE_M] {
            let q = self.at(s, x, self.flight_y(s));
            if let Some(a) = prev {
                b.wall_over(a, q, 0.2, guard_m);
            }
            prev = Some(q);
        }
        let path = self.rail_path(GATE_M * 0.25);
        for w in path.windows(2) {
            let (a, c) = (w[0], w[1]);
            b.wall_over([a[0], sy(a), a[1]], [c[0], sy(c), c[1]], 0.2, guard_m);
        }
    }

    // ------------------------------------------------------------- the parts

    /// The escalator's band: its cladding's left and right, its steps' left and right (x).
    fn esc_x(&self) -> (f64, f64, f64, f64) {
        let xl = -self.half;
        let xs0 = xl + ESC_CLAD_M;
        let xs1 = xs0 + self.esc_w;
        (xl, xs0, xs1, xs1 + ESC_CLAD_M)
    }

    fn divider_x(&self) -> f64 {
        self.esc_x().3 + GAP_M * 0.5
    }

    /// One face of a quad, turned to face `toward` (one face only: the baked sky differs face to face, and two
    /// coplanar faces would fight).
    fn face(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, colour: Rgb, toward: V3) {
        let (e, f) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [d[0] - a[0], d[1] - a[1], d[2] - a[2]]);
        let n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
        if n[0] * toward[0] + n[1] * toward[1] + n[2] * toward[2] >= 0.0 {
            m.quad(a, b, c, d, colour);
        } else {
            m.quad(d, c, b, a, colour);
        }
    }

    /// A plan direction (s along the run, x to the right) as a world vector.
    fn dir(&self, s: f64, x: f64, y: f64) -> V3 {
        [self.u[0] * s + self.r[0] * x, y, self.u[1] * s + self.r[1] * x]
    }

    /// A horizontal quad facing up over s0..s1, x0..x1 at y.
    fn floor_quad(&self, m: &mut MeshArrays, s0: f64, s1: f64, x0: f64, x1: f64, y: f64, colour: Rgb) {
        m.quad_n(self.at(s0, x0, y), self.at(s0, x1, y), self.at(s1, x1, y), self.at(s1, x0, y), colour, [0.0, 1.0, 0.0]);
    }

    fn draw_walls(&self, b: &mut B, sy: &dyn Fn([f64; 2]) -> f64) {
        let (h, c) = (self.half, self.arc_s());
        // the side walls, down the run: to the street over the open well, to the soffit past the far end's start;
        // grimed for half a metre over the steps
        let mut cuts = vec![0.0, self.s_top, c, self.s_foot, self.s_end];
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        let mut ss = vec![];
        for w in cuts.windows(2) {
            let n = ((w[1] - w[0]) / 1.5).ceil().max(1.0) as usize;
            for k in 0..n {
                ss.push((w[0] + (w[1] - w[0]) * k as f64 / n as f64, w[0] + (w[1] - w[0]) * (k + 1) as f64 / n as f64));
            }
        }
        for side in [-1.0, 1.0] {
            let x = side * h;
            let inward = self.dir(0.0, -side, 0.0);
            let m = b.mi("well-wall");
            for (i, &(s0, s1)) in ss.iter().enumerate() {
                // each pour's own tone and its run-off stain (INFERRED: the references' walls vary a few per cent
                // panel to panel), hashed from the panel: deterministic
                let hash = ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ if side < 0.0 { 0xA5A5 } else { 0x5A5A }).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
                let tone = 0.90 + 0.12 * (hash % 1000) as f64 / 1000.0;
                let wall = [WALL[0] * tone, WALL[1] * tone, WALL[2] * tone];
                let open = (s0 + s1) * 0.5 < c;
                let top = |s: f64| if open { sy(self.xz(s, x)) } else { self.head_at(s) };
                let (b0, b1) = (self.flight_y(s0) - 0.25, self.flight_y(s1) - 0.25);
                let (g0, g1) = (self.flight_y(s0) + 0.55, self.flight_y(s1) + 0.55);
                let (t0, t1) = (top(s0), top(s1));
                Self::face(m, self.at(s0, x, b0), self.at(s1, x, b1), self.at(s1, x, g1.min(t1)), self.at(s0, x, g0.min(t0)), WALL_DIRT, inward);
                if t0 > g0 || t1 > g1 {
                    Self::face(m, self.at(s0, x, g0.min(t0)), self.at(s1, x, g1.min(t1)), self.at(s1, x, t1), self.at(s0, x, t0), wall, inward);
                }
            }
        }
        // the portal head round the far end, from the soffit up to the street, with its band of circle reliefs
        let arc = |a: f64, rad: f64| (c + rad * a.sin(), -rad * a.cos());
        let m = b.mi("well-wall");
        for k in 0..ARC_SEGS {
            let (a0, a1) = (k as f64 / ARC_SEGS as f64 * PI, (k + 1) as f64 / ARC_SEGS as f64 * PI);
            let (p0, p1) = (arc(a0, h), arc(a1, h));
            let (q0, q1) = (self.xz(p0.0, p0.1), self.xz(p1.0, p1.1));
            let (h0, h1) = (self.head_at(p0.0), self.head_at(p1.0));
            let am = (a0 + a1) * 0.5;
            let inward = self.dir(-am.sin(), am.cos(), 0.0);
            // Deeper weathered board-formed tone along curved portal head + darker shadow lip near soffit
            let head_mid = (h0 + sy(q0)) * 0.5;
            let head_mid1 = (h1 + sy(q1)) * 0.5;
            Self::face(m, self.at(p0.0, p0.1, h0), self.at(p1.0, p1.1, h1), self.at(p1.0, p1.1, head_mid1), self.at(p0.0, p0.1, head_mid), [0.58, 0.54, 0.46], inward);
            Self::face(m, self.at(p0.0, p0.1, head_mid), self.at(p1.0, p1.1, head_mid1), [q1[0], sy(q1), q1[1]], [q0[0], sy(q0), q0[1]], [0.68, 0.64, 0.55], inward);
            // the head's soffit out to the side walls (the far end's corners), facing down: shaded concrete soffit
            let side = if 2 * k < ARC_SEGS { -h } else { h };
            let (y0, y1) = (h0 - 0.01, h1 - 0.01);
            Self::face(m, self.at(p0.0, p0.1, y0), self.at(p0.0, side, y0), self.at(p1.0, side, y1), self.at(p1.0, p1.1, y1), [0.50, 0.47, 0.40], [0.0, -1.0, 0.0]);
        }
        let band = self.head_at(self.open) + 0.32;
        let n = (PI * h / FRIEZE_PITCH_M).floor() as usize;
        for k in 0..n {
            let a = (k as f64 + 0.5) / n as f64 * PI;
            let (s, x) = arc(a, h - 0.045);
            let t = [a.cos() * self.u[0] + a.sin() * self.r[0], 0.0, a.cos() * self.u[1] + a.sin() * self.r[1]]; // along the arc
            let o = self.at(s, x, 0.0);
            let full = k % 2 == 0;
            let segs = 12;
            let (cy, from, to) = if full { (band, 0.0, 2.0 * PI) } else { (band - FRIEZE_R, 0.0, PI) };
            let pt = |ang: f64| [o[0] + t[0] * FRIEZE_R * ang.cos(), cy + FRIEZE_R * ang.sin(), o[2] + t[2] * FRIEZE_R * ang.cos()];
            let centre = [o[0], cy, o[2]];
            // out to the wall: deep 45 mm architectural cast-concrete relief rim
            let out = [a.sin() * self.u[0] - a.cos() * self.r[0], a.sin() * self.u[1] - a.cos() * self.r[1]];
            let back = |q: V3| [q[0] + out[0] * 0.045, q[1], q[2] + out[1] * 0.045];
            let inward = [-out[0], 0.0, -out[1]];
            for i in 0..segs {
                let (e0, e1) = (from + (to - from) * i as f64 / segs as f64, from + (to - from) * (i + 1) as f64 / segs as f64);
                Self::face(m, centre, pt(e0), pt(e1), pt(e1), [0.54, 0.50, 0.42], inward);
                let em = (e0 + e1) * 0.5;
                Self::face(m, pt(e0), pt(e1), back(pt(e1)), back(pt(e0)), [0.40, 0.37, 0.31], [t[0] * em.cos(), em.sin(), t[2] * em.cos()]);
            }
        }
        // the covered part's soffit, from the far end to the body's end (where the station's ceiling takes over: a
        // hand's breadth under it, so the two overlap without fighting)
        let s1 = self.s_body().min(self.s_end);
        let n = ((s1 - self.open) / 1.0).ceil().max(1.0) as usize;
        for k in 0..n {
            let (a, c) = (self.open + (s1 - self.open) * k as f64 / n as f64, self.open + (s1 - self.open) * (k + 1) as f64 / n as f64);
            let (ya, yc) = (self.head_at(a) - 0.01, self.head_at(c) - 0.01);
            Self::face(m, self.at(a, -h, ya), self.at(c, -h, yc), self.at(c, h, yc), self.at(a, h, ya), WALL, [0.0, -1.0, 0.0]);
        }
        // where the covered run meets the concourse, a bulkhead down from the soffit to the station's clear height
        // (`ceilingClearMin`): the concourse's own ceiling hangs lower there, and from the flight its top would show
        // (a cell's reach before the body's end: the concourse's cells start within one of it, `over_flight`)
        let sb = self.s_body() - 0.4;
        let (yb, yt) = (self.floor_y + self.clear_min, self.head_at(sb) - 0.01);
        if yt > yb + 0.05 {
            Self::face(m, self.at(sb, -h, yb), self.at(sb, h, yb), self.at(sb, h, yt), self.at(sb, -h, yt), WALL, self.dir(-1.0, 0.0, 0.0));
        }
        // the concrete landing at the open end across the full well width, plus continuous sub-landing sealing
        // under the balustrade/newel zones and floor plate so zero void light-leak crack ever opens beside the divider
        let (_, xs0, xs1, _) = self.esc_x();
        let wf = b.mi("well-floor");
        self.floor_quad(wf, 0.0, MOUTH_M, -h, h, self.top_y, FLOOR);
        self.floor_quad(wf, MOUTH_M - 0.02, self.s_top + 0.04, -h, xs0 + 0.02, self.top_y - 0.002, FLOOR);
        self.floor_quad(wf, MOUTH_M - 0.02, self.s_top + 0.04, xs1 - 0.02, h, self.top_y - 0.002, FLOOR);
        self.floor_quad(wf, MOUTH_M - 0.02, MOUTH_M + PLATE_M + 0.02, xs0, xs1, self.top_y - 0.002, FLOOR);
    }

    fn draw_escalator(&self, b: &mut B) {
        let (xl, xs0, xs1, xr) = self.esc_x();
        // floor access plates recessed flush into machined stainless threshold frames (zero raised flap edge)
        {
            let m = b.mi("stainless");
            for (s0, s1, y0) in [(MOUTH_M, MOUTH_M + PLATE_M, self.top_y), (self.s_end - PLATE_M, self.s_end, self.floor_y)] {
                let smid = (s0 + s1) * 0.5;
                // Flush recessed stainless access plate (+1.2 mm above concrete slab) framed inside machined dark trim channel
                self.floor_quad(m, s0 - 0.035, s1 + 0.015, xs0 - 0.015, xs1 + 0.015, y0 + 0.0008, STEEL_DARK);
                self.floor_quad(m, s0 + 0.008, s1 - 0.004, xs0 + 0.012, xs1 - 0.012, y0 + 0.0016, STEEL);
                // Crisp flush center hatch split seam
                self.floor_quad(m, smid - 0.005, smid + 0.005, xs0 + 0.012, xs1 - 0.012, y0 + 0.0020, STEEL_DARK);
            }
        }
        {
            let m = b.mi("paint");
            self.floor_quad(m, MOUTH_M + PLATE_M - 0.06, MOUTH_M + PLATE_M, xs0, xs1, self.top_y + 0.0032, YELLOW);
            self.floor_quad(m, self.s_end - PLATE_M, self.s_end - PLATE_M + 0.06, xs0, xs1, self.floor_y + 0.0032, YELLOW);
        }
        // the steps, one pitch apart along the run from under the top plate to under the bottom one (the
        // flat steps, the incline and the flat steps again: each tread at its back's height on the noses' path,
        // so a step moved one pitch on along the path is the next): each cast tread edged in yellow, a cleated
        // riser under its nose. One part ("esc-steps"), which the city's vertex shader runs along the belt
        // (`conveyor`; eo-render escalators.rs).
        let c = self.conveyor(0.0);
        let (a, z) = (c.s0 - c.pitch, c.s1 + c.pitch);
        let n = ((z - a) / c.pitch).ceil() as usize;
        let m = b.mi("esc-steps");
        for k in 0..n {
            let (s0, s1) = (a + k as f64 * c.pitch, a + (k + 1) as f64 * c.pitch);
            let y = c.y_at(s0);
            // under the nose down to the path, or a riser's height on the landings (hidden by the next tread there)
            let low = c.y_at(s1).min(y - c.pitch * c.tan);
            self.floor_quad(m, s0, s1, xs0 + 0.005, xs1 - 0.005, y, ALU);
            self.floor_quad(m, s1 - 0.035, s1, xs0 + 0.005, xs1 - 0.005, y + 0.003, YELLOW);
            self.floor_quad(m, s0, s1 - 0.035, xs0 + 0.005, xs0 + 0.04, y + 0.003, YELLOW);
            self.floor_quad(m, s0, s1 - 0.035, xs1 - 0.04, xs1 - 0.005, y + 0.003, YELLOW);
            Self::face(m, self.at(s1, xs0 + 0.005, low), self.at(s1, xs1 - 0.005, low), self.at(s1, xs1 - 0.005, y), self.at(s1, xs0 + 0.005, y), ALU_DARK, self.dir(1.0, 0.0, 0.0));
        }
        // the balustrades: brushed stainless from the truss up to the handrail line, darker inner kick skirts along
        // the steps, smooth 28-segment rounded newels, and continuous black rubber handrails (in `rubber` mesh)
        let top_newel = MOUTH_M + NEWEL_R;
        let bot_newel = self.s_end - PLATE_M + 0.2 - NEWEL_R;
        let hand = |s: f64| self.flight_y(s) + BALUSTRADE_H;
        let mut prof: Vec<f64> = vec![top_newel, self.s_top, self.s_foot, bot_newel];
        let n_mid = ((self.s_foot - self.s_top) / 1.0).ceil() as usize;
        for k in 1..n_mid {
            prof.push(self.s_top + (self.s_foot - self.s_top) * k as f64 / n_mid as f64);
        }
        prof.sort_by(f64::total_cmp);
        // (the left one's outer face a little off the well wall)
        for (x_in, x_out) in [(xs0, xl + 0.02), (xs1, xr)] {
            let xm = (x_in + x_out) * 0.5;
            // each face outward: the inner toward the steps, the outer away
            let k = (x_in - x_out).signum();
            let normal = |x: f64| if x == x_in { self.dir(0.0, k, 0.0) } else { self.dir(0.0, -k, 0.0) };
            let sm = b.mi("stainless");
            for w in prof.windows(2) {
                let (s0, s1) = (w[0], w[1]);
                let (lo0, lo1) = (self.flight_y(s0) - 0.3, self.flight_y(s1) - 0.3);
                let (sk0, sk1) = (self.flight_y(s0) + 0.24, self.flight_y(s1) + 0.24);
                let (hi0, hi1) = (hand(s0), hand(s1));
                // inner face: darker kick-skirt panel below + brushed stainless upper balustrade
                Self::face(sm, self.at(s0, x_in, lo0), self.at(s1, x_in, lo1), self.at(s1, x_in, sk1), self.at(s0, x_in, sk0), STEEL_DARK, normal(x_in));
                Self::face(sm, self.at(s0, x_in, sk0), self.at(s1, x_in, sk1), self.at(s1, x_in, hi1), self.at(s0, x_in, hi0), STEEL, normal(x_in));
                // outer face: full stainless cladding + dark horizontal trim reveal near base
                Self::face(sm, self.at(s0, x_out, lo0), self.at(s1, x_out, lo1), self.at(s1, x_out, hi1), self.at(s0, x_out, hi0), STEEL, normal(x_out));
                // top deck cap under the rubber handrail
                Self::face(sm, self.at(s0, x_in, hi0), self.at(s1, x_in, hi1), self.at(s1, x_out, hi1), self.at(s0, x_out, hi0), STEEL_DARK, [0.0, 1.0, 0.0]);
            }
            // the newels: smooth 28-segment circular stainless nose each end
            let segs = 28;
            for (sc, dir, y0) in [(top_newel, -1.0, self.top_y), (bot_newel, 1.0, self.floor_y)] {
                let yc = y0 + BALUSTRADE_H - NEWEL_R;
                let pt = |a: f64, x: f64| self.at(sc + dir * NEWEL_R * a.sin(), x, yc + NEWEL_R * a.cos());
                for i in 0..segs {
                    let (a0, a1) = (PI * i as f64 / segs as f64, PI * (i + 1) as f64 / segs as f64);
                    for x in [x_in, x_out] {
                        Self::face(sm, self.at(sc, x, yc), pt(a0, x), pt(a1, x), pt(a1, x), STEEL, normal(x));
                    }
                    let am = (a0 + a1) * 0.5;
                    Self::face(sm, pt(a0, x_in), pt(a1, x_in), pt(a1, x_out), pt(a0, x_out), STEEL_DARK, self.dir(dir * am.sin(), 0.0, am.cos()));
                }
                // the newel's foot down to the landing (seated cleanly into the concrete slab)
                let low = pt(PI, x_in);
                for x in [x_in, x_out] {
                    Self::face(sm, self.at(sc, x, y0 - 0.02), self.at(sc + dir * NEWEL_R, x, y0 - 0.02), self.at(sc + dir * NEWEL_R, x, low[1]), self.at(sc, x, low[1]), STEEL_DARK, normal(x));
                }
            }
            // continuous smooth black rubber handrail in `rubber` material along top runs AND 28-segment newel loops
            let rm = b.mi("rubber");
            for (sc, dir, y0) in [(top_newel, -1.0, self.top_y), (bot_newel, 1.0, self.floor_y)] {
                let yc = y0 + BALUSTRADE_H - NEWEL_R;
                let r_hr = NEWEL_R + 0.032;
                let hpt = |a: f64| self.at(sc + dir * r_hr * a.sin(), xm, yc + r_hr * a.cos());
                for i in 0..segs {
                    // slight angular overlap eliminates facet seams around the curved newel
                    let a0 = (PI * i as f64 / segs as f64 - 0.015).max(0.0);
                    let a1 = (PI * (i + 1) as f64 / segs as f64 + 0.015).min(PI);
                    rm.beam(hpt(a0), hpt(a1), 0.088, 0.062, RUBBER);
                }
            }
            for w in prof.windows(2) {
                rm.beam(self.at(w[0], xm, hand(w[0]) + 0.032), self.at(w[1], xm, hand(w[1]) + 0.032), 0.088, 0.062, RUBBER);
            }
        }
    }

    fn draw_stair(&self, b: &mut B) {
        let (_, _, _, xr) = self.esc_x();
        let (xa, xb) = (xr, self.half);
        // the top landing to the first riser
        let n = ((self.top_y - self.floor_y) / STAIR_RISER_M).round().max(1.0) as usize;
        let d = (self.s_foot - self.s_top) / n as f64;
        let rise = (self.top_y - self.floor_y) / n as f64;
        let fl = b.mi("well-floor");
        self.floor_quad(fl, MOUTH_M, self.s_top, xa, xb, self.top_y, FLOOR);
        for k in 0..n {
            let (s0, s1, y) = (self.s_top + k as f64 * d, self.s_top + (k + 1) as f64 * d, self.top_y - k as f64 * rise);
            let fl = b.mi("well-floor");
            self.floor_quad(fl, s0, s1, xa, xb, y, FLOOR);
            Self::face(fl, self.at(s1, xa, y - rise), self.at(s1, xb, y - rise), self.at(s1, xb, y), self.at(s1, xa, y), FLOOR, self.dir(1.0, 0.0, 0.0));
            self.floor_quad(b.mi("paint"), s1 - 0.05, s1, xa, xb, y + 0.003, YELLOW);
        }
        self.floor_quad(b.mi("paint"), self.s_top - 0.05, self.s_top, xa, xb, self.top_y + 0.003, YELLOW);
        self.floor_quad(b.mi("well-floor"), self.s_foot, self.s_end, xa, xb, self.floor_y + 0.003, FLOOR);
        // handrails: grounded on stainless stanchions where above the retaining wall (including top landing) and
        // wall-bracketed once down inside the concrete retaining wall, eliminating any floating return hooks
        let nose = |s: f64| self.flight_y(s) + rise * 0.5 + self.handrail;
        let (s0, s1) = (self.s_top - 0.3, self.s_foot + 0.3);
        let pts = [s0, self.s_top, self.s_foot, s1];
        let sm = b.mi("stainless");
        for (x, wall) in [(xb - 0.09, true), (xa + 0.05, false)] {
            for w in pts.windows(2) {
                sm.beam(self.at(w[0], x, nose(w[0])), self.at(w[1], x, nose(w[1])), 0.045, 0.045, STEEL);
            }
            let posts = ((s1 - s0) / 1.5).ceil() as usize;
            for k in 0..=posts {
                let s = s0 + (s1 - s0) * k as f64 / posts as f64;
                let hy = nose(s);
                let has_wall = wall && hy <= self.top_y - 0.08;
                if has_wall {
                    sm.beam(self.at(s, xb, hy - 0.07), self.at(s, x, hy - 0.07), 0.025, 0.025, STEEL);
                    sm.beam(self.at(s, x, hy - 0.07), self.at(s, x, hy), 0.022, 0.022, STEEL);
                } else {
                    let foot = if s < self.s_top { self.top_y } else if s > self.s_foot { self.floor_y } else { self.flight_y(s) + rise * 0.5 };
                    sm.beam(self.at(s, x, foot), self.at(s, x, hy), 0.042, 0.042, STEEL);
                    // seated stainless floor flange at the foot of each stanchion
                    sm.beam(self.at(s, x, foot), self.at(s, x, foot + 0.018), 0.09, 0.09, STEEL_DARK);
                }
            }
        }
    }

    /// The railing's path at the coping's middle: from `s0` along the left side, round the far end, back along
    /// the right side (plan points).
    fn rail_path(&self, s0: f64) -> Vec<[f64; 2]> {
        let (rad, c) = (self.half - 0.05 + COPING_W * 0.5, self.arc_s());
        let mut v = vec![];
        let n = ((c - s0) / 1.0).ceil().max(1.0) as usize;
        for k in 0..=n {
            v.push(self.xz(s0 + (c - s0) * k as f64 / n as f64, -rad));
        }
        for k in 1..ARC_SEGS {
            let a = k as f64 / ARC_SEGS as f64 * PI;
            v.push(self.xz(c + rad * a.sin(), -rad * a.cos()));
        }
        for k in (0..=n).rev() {
            v.push(self.xz(s0 + (c - s0) * k as f64 / n as f64, rad));
        }
        v
    }

    fn draw_street(&self, b: &mut B, sy: &dyn Fn([f64; 2]) -> f64) {
        let y = |q: [f64; 2]| sy(q);
        // the granite coping round the sides and the far end
        let path = self.rail_path(0.0);
        {
            let m = b.m("granite");
            for w in path.windows(2) {
                let (a, c) = (w[0], w[1]);
                let (ya, yc) = (y(a), y(c));
                let mid = (COPING_H - 0.05) * 0.5;
                m.beam([a[0], ya + mid, a[1]], [c[0], yc + mid, c[1]], COPING_W, COPING_H + 0.05, GRANITE);
            }
        }
        // the railing on it: top and bottom rails, posts every RAIL_POST_M, bars between (the gates' stretch at
        // each end left to them)
        let rail = self.rail_path(GATE_M);
        let m = b.m("bronze");
        for w in rail.windows(2) {
            let (a, c) = (w[0], w[1]);
            let (ya, yc) = (y(a), y(c));
            m.beam([a[0], ya + RAIL_H, a[1]], [c[0], yc + RAIL_H, c[1]], 0.05, 0.04, BRONZE);
            m.beam([a[0], ya + COPING_H + 0.1, a[1]], [c[0], yc + COPING_H + 0.1, c[1]], 0.04, 0.03, BRONZE);
        }
        let total: f64 = rail.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
        let bars = (total / RAIL_BAR_M).round() as usize;
        let per_post = (RAIL_POST_M / RAIL_BAR_M).round() as usize;
        for k in 0..=bars {
            let q = along(&rail, total * k as f64 / bars as f64);
            let yq = y(q);
            if k % per_post == 0 || k == bars {
                m.beam([q[0], yq + COPING_H, q[1]], [q[0], yq + RAIL_H + 0.02, q[1]], 0.05, 0.05, BRONZE);
            } else {
                m.beam([q[0], yq + COPING_H + 0.1, q[1]], [q[0], yq + RAIL_H, q[1]], 0.02, 0.02, BRONZE);
            }
        }
        // stainless at the open end: the corner posts, the gates folded back along the railing, the divider's post
        let sm = b.m("stainless");
        let rad = self.half - 0.05 + COPING_W * 0.5;
        for side in [-1.0, 1.0] {
            let c = self.xz(0.12, side * rad);
            sm.beam([c[0], y(c), c[1]], [c[0], y(c) + 1.3, c[1]], 0.2, 0.2, STEEL);
            let (g0, g1) = (self.xz(0.25, side * rad), self.xz(GATE_M, side * rad));
            let (y0, y1) = (y(g0) + COPING_H + 0.05, y(g0) + 1.18);
            sm.beam([g0[0], y1, g0[1]], [g1[0], y1, g1[1]], 0.04, 0.05, STEEL);
            sm.beam([g0[0], y0, g0[1]], [g1[0], y0, g1[1]], 0.04, 0.05, STEEL);
            for k in 0..=7 {
                let f = k as f64 / 7.0;
                let q = [g0[0] + (g1[0] - g0[0]) * f, g0[1] + (g1[1] - g0[1]) * f];
                let wdt = if k == 0 || k == 7 { 0.05 } else { 0.022 };
                sm.beam([q[0], y0, q[1]], [q[0], y1, q[1]], wdt, wdt, STEEL);
            }
        }
        let dp = self.xz(0.3, self.divider_x());
        let yd = y(dp);
        // Stepped brushed stainless divider bollard with dark recessed collar, beveled cap, and anchor base plate
        sm.beam([dp[0], yd, dp[1]], [dp[0], yd + 0.024, dp[1]], 0.22, 0.22, STEEL_DARK);
        sm.beam([dp[0], yd + 0.024, dp[1]], [dp[0], yd + 0.94, dp[1]], 0.115, 0.115, STEEL);
        sm.beam([dp[0], yd + 0.94, dp[1]], [dp[0], yd + 0.975, dp[1]], 0.102, 0.102, STEEL_DARK);
        sm.beam([dp[0], yd + 0.975, dp[1]], [dp[0], yd + 1.045, dp[1]], 0.115, 0.115, STEEL);
        sm.beam([dp[0], yd + 1.045, dp[1]], [dp[0], yd + 1.065, dp[1]], 0.128, 0.128, STEEL_DARK);
    }
}

/// The point `t` metres along a plan polyline (its end past its length).
fn along(path: &[[f64; 2]], t: f64) -> [f64; 2] {
    let mut left = t;
    let n = path.len();
    for i in 0..n.saturating_sub(1) {
        let (a, c) = (path[i], path[i + 1]);
        let len = (c[0] - a[0]).hypot(c[1] - a[1]);
        if left <= len || i + 2 == n {
            let f = (left / len.max(1e-9)).clamp(0.0, 1.0);
            return [a[0] + (c[0] - a[0]) * f, a[1] + (c[1] - a[1]) * f];
        }
        left -= len;
    }
    path.last().copied().unwrap_or([0.0, 0.0])
}
