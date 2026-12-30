//! Crash marks (Docs/CAR-MATERIALS-PLAN.md, step CM11): how deep a hit dents a car, and how
//! the dent moves the coarse cage that the drawn body follows. Pure maths, f64, no rendering
//! and no state outside the values passed in, so the authoritative side and every client
//! get the same dent from the same contacts.
//!
//! - **Depth from energy** (section 11.3). Campbell's linear crush model: the crush force per
//!   metre of width is `A + B C` at crush depth `C`, so a uniform crush over a width `w`
//!   absorbs `w (A C + B C^2 / 2 + A^2 / (2 B))`. `A` and `B` per body class are fitted from
//!   NHTSA barrier tests (`data/crush-stiffness.json`). A hit crushes most at its centre and
//!   less towards the edges of the width it engages, as the tests' six-point profiles do
//!   (`Crush::edge_ratio`), and never deeper than the class's deepest measured static crush.
//!   `Crush::for_model` gives a fleet body its class's row at the body's own mass.
//! - **One dent per hit.** The contact step feeds every tick's contact to `CrashMarks`; the
//!   contacts near one another within `SETTLE_S` of the first are one hit, which settles once
//!   into one `Dent`.
//! - **The gate.** A hit whose energy is at or under the energy the body takes with no
//!   permanent crush (`Crush::no_crush_energy_j`: Campbell's `w A^2 / (2 B)`, a barrier hit
//!   at the no-damage speed `b0`) leaves nothing, and leaves no state behind: kerb strikes,
//!   nudges and a long slow push (a run of such windows) never add up to a dent.
//! - **The cage moves inward only** (`cage_offsets`). A dent pushes the body's face back by
//!   its depth along its direction, with a falloff across the hit from its centre, and
//!   shortens the crush zone behind the face evenly; a point is never pulled back out, and a
//!   hit that would crush no deeper than the dent already there changes nothing (a reload
//!   follows the same force line: the energy that made a dent is the energy needed to deepen
//!   it).

use crate::traffic_contact::TrafficModel;
use crate::vehicle::VehicleModel;
use glam::DVec3;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The fitted crush table: Campbell's A and B, the crush width, the edge ratio and the dent cap
/// per fleet crush class, each measured row with the NHTSA barrier tests it comes from.
/// Written by `scripts/assets/enhance-vehicles/fit_crush.py`; sources in its NOTICE.
pub const CRUSH_STIFFNESS: &str = include_str!("../data/crush-stiffness.json");

/// One crush class of `data/crush-stiffness.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct CrushRow {
    /// "measured" (fitted from the class's own barrier tests) or "estimate" (no test: the nearest class).
    pub status: String,
    pub a_n_per_m: f64,
    pub b_n_per_m2: f64,
    pub max_crush_m: f64,
    pub crush_width_m: f64,
    pub edge_ratio: f64,
    /// The mass A and B belong to (the class's mass per crush width times its crush width).
    pub test_mass_kg: f64,
    /// The 10th and 90th percentile of the class's measured maximum crush (measured rows).
    #[serde(default)]
    pub max_crush_p10_p90_m: Option<[f64; 2]>,
    pub sources: Vec<String>,
}

impl CrushRow {
    pub fn crush(&self) -> Crush {
        Crush {
            a_n_per_m: self.a_n_per_m,
            b_n_per_m2: self.b_n_per_m2,
            max_crush_m: self.max_crush_m,
            full_width_m: self.crush_width_m,
            edge_ratio: self.edge_ratio,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct CrushTable {
    /// The barrier speed under which a hit leaves no permanent crush, m/s (the bumper standard's 2.5 mph).
    pub b0_m_per_s: f64,
    pub classes: BTreeMap<String, CrushRow>,
}

/// The tracked crush table, parsed once.
pub fn crush_table() -> &'static CrushTable {
    static TABLE: OnceLock<CrushTable> = OnceLock::new();
    TABLE.get_or_init(|| serde_json::from_str(CRUSH_STIFFNESS).expect("eo-player/data/crush-stiffness.json"))
}

/// The crush class (the table's key) of a fleet body.
pub fn crush_class(model: TrafficModel) -> &'static str {
    match model {
        TrafficModel::Road(VehicleModel::Hatchback | VehicleModel::MetroSport) => "hatchback",
        TrafficModel::Road(VehicleModel::DeliveryVan) => "van",
        TrafficModel::Road(VehicleModel::LocalCoupe) | TrafficModel::Coupe => "coupe",
        TrafficModel::Road(_) | TrafficModel::Taxi | TrafficModel::PatrolSedan => "sedan",
        TrafficModel::Wagon => "wagon",
        TrafficModel::MidEngineCoupe => "midEngineCoupe",
        TrafficModel::CompactSuv => "compactSuv",
        TrafficModel::PatrolSuv => "midSuv",
        TrafficModel::FullSizeSuv => "fullSizeSuv",
        TrafficModel::Minivan => "minivan",
        TrafficModel::Pickup => "pickup",
        TrafficModel::BoxTruck => "boxTruck",
        TrafficModel::CityBus => "cityBus",
    }
}

/// Seconds from a hit's first contact during which contacts join it; then it settles once.
/// The settling window of about a second of the 2026 soft-body write-up (plan section 11.2,
/// family 4). Estimate, measured in CM11's crash fixture (plan 11.4).
pub const SETTLE_S: f64 = 1.0;

/// The narrowest width a hit engages, m: the 254 mm pole of FMVSS 214's side pole test
/// (49 CFR 571.214), the narrowest standard crash object. A contact that reports less is
/// taken at this width. Estimate, measured in CM11's crash fixture.
pub const MIN_WIDTH_M: f64 = 0.254;

/// The crush profile's edge ratio is kept inside this range so a hit's footprint stays
/// finite (1 would be a flat profile of infinite reach).
const EDGE_RATIO_RANGE: (f64, f64) = (0.05, 0.95);

/// Campbell's linear crush model for one body (plan section 11.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crush {
    /// A: the crush force per metre of width before any permanent crush, N/m.
    pub a_n_per_m: f64,
    /// B: the crush stiffness, N/m per metre of crush (N/m^2).
    pub b_n_per_m2: f64,
    /// The dent cap: the deepest maximum static crush measured in the class's barrier tests, m.
    pub max_crush_m: f64,
    /// The widest a hit engages: the class's full-width barrier crush width (median), m.
    pub full_width_m: f64,
    /// How far the crush falls off at the edges of the engaged width: `(C1 + C6) / 2` over the
    /// maximum crush, the median of the class's barrier tests.
    pub edge_ratio: f64,
}

impl Crush {
    /// A fleet body's crush: its class's row of the fitted table at the body's own mass.
    pub fn for_model(model: TrafficModel) -> Self {
        let row = &crush_table().classes[crush_class(model)];
        row.crush().at_mass(row.test_mass_kg, model.reference().mass_kg)
    }

    /// The same class at another mass: A and B scale with mass per width at the class's own
    /// no-damage speed and crush slope (`A = m b0 b1 / L`, `B = m b1^2 / L`), so a barrier
    /// hit at a given speed crushes a heavier car of the class as deep as a lighter one.
    pub fn at_mass(self, class_mass_kg: f64, mass_kg: f64) -> Self {
        let k = mass_kg / class_mass_kg;
        Self { a_n_per_m: self.a_n_per_m * k, b_n_per_m2: self.b_n_per_m2 * k, ..self }
    }

    /// The width a contact engages, clamped to [`MIN_WIDTH_M`, the class's full width].
    pub fn engaged_width_m(&self, width_m: f64) -> f64 {
        let w = if width_m.is_finite() { width_m } else { self.full_width_m };
        w.clamp(MIN_WIDTH_M.min(self.full_width_m), self.full_width_m)
    }

    /// The energy a hit over `width_m` takes with no permanent crush, J: `w A^2 / (2 B)`.
    pub fn no_crush_energy_j(&self, width_m: f64) -> f64 {
        self.engaged_width_m(width_m) * self.a_n_per_m * self.a_n_per_m / (2.0 * self.b_n_per_m2)
    }

    /// The footprint of a hit over `width_m`: the radius across the hit at which the crush
    /// falls to nothing, m. The falloff is `(1 - (r / R)^2)^2`, and R is set so the crush at
    /// the edges of the engaged width is `edge_ratio` of the centre's.
    pub fn radius_m(&self, width_m: f64) -> f64 {
        0.5 * self.engaged_width_m(width_m) / self.edge_reach()
    }

    /// `u`, the engaged half-width over the footprint radius: `(1 - u^2)^2 = edge_ratio`.
    fn edge_reach(&self) -> f64 {
        let rho = self.edge_ratio.clamp(EDGE_RATIO_RANGE.0, EDGE_RATIO_RANGE.1);
        (1.0 - rho.sqrt()).sqrt()
    }

    /// The two integrals of the crush profile over the engaged width, per unit of crush at the
    /// centre: (the width-weighted crush, the width-weighted squared crush), m.
    fn profile(&self, width_m: f64) -> (f64, f64) {
        let u = self.edge_reach();
        let r = 0.5 * self.engaged_width_m(width_m) / u;
        let (u2, u3) = (u * u, u * u * u);
        let i1 = u - 2.0 * u3 / 3.0 + u3 * u2 / 5.0;
        let i2 = u - 4.0 * u3 / 3.0 + 6.0 * u3 * u2 / 5.0 - 4.0 * u3 * u2 * u2 / 7.0 + u3 * u3 * u3 / 9.0;
        (2.0 * r * i1, 2.0 * r * i2)
    }

    /// The force of a crush over `width_m` against its depth at the centre: where it starts, N,
    /// and what it gains a metre, N/m (the slope of `energy_j`).
    pub fn force_line(&self, width_m: f64) -> [f64; 2] {
        let (p1, p2) = self.profile(width_m);
        [self.a_n_per_m * p1, self.b_n_per_m2 * p2]
    }

    /// The energy that crushes the centre of a hit over `width_m` to `depth_m`, J:
    /// `w A^2 / (2 B)` plus the integral over the engaged width of `A c + B c^2 / 2` along the
    /// crush profile. For a flat profile this is Campbell's `w (A C + B C^2 / 2 + A^2 / (2 B))`.
    pub fn energy_j(&self, depth_m: f64, width_m: f64) -> f64 {
        let (p1, p2) = self.profile(width_m);
        let d = depth_m.max(0.0);
        self.no_crush_energy_j(width_m) + self.a_n_per_m * d * p1 + 0.5 * self.b_n_per_m2 * d * d * p2
    }

    /// How deep a hit that this body absorbs `energy_j` of over `width_m` crushes it at the
    /// centre, m (`energy_j` inverted): 0 at or under the no-crush energy, never past the cap.
    pub fn depth_m(&self, energy_j: f64, width_m: f64) -> f64 {
        let spare = energy_j - self.no_crush_energy_j(width_m);
        if !(spare > 0.0) {
            return 0.0;
        }
        let (p1, p2) = self.profile(width_m);
        let (a, b) = (self.a_n_per_m * p1, 0.5 * self.b_n_per_m2 * p2);
        // b d^2 + a d - spare = 0, written to keep its precision for small energies.
        let d = 2.0 * spare / (a + (a * a + 4.0 * b * spare).sqrt());
        d.min(self.max_crush_m)
    }
}

/// How the kinetic energy a pair loses in a contact splits between the two bodies, J. The
/// contact force is equal and opposite, and under Campbell's model a body that takes a force
/// F over a width w absorbs `F^2 / (2 w B)`, so each body's share goes as `1 / (w B)`: the
/// softer or narrower-engaged body takes more. A body against the fixed world takes it all.
pub fn energy_shares(lost_j: f64, a: &Crush, a_width_m: f64, b: &Crush, b_width_m: f64) -> [f64; 2] {
    let ca = 1.0 / (a.engaged_width_m(a_width_m) * a.b_n_per_m2);
    let cb = 1.0 / (b.engaged_width_m(b_width_m) * b.b_n_per_m2);
    let lost = lost_j.max(0.0);
    let sa = lost * ca / (ca + cb);
    [sa, lost - sa]
}

/// One body's contact in one tick, as the contact step sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// The authoritative clock, s.
    pub time_s: f64,
    /// Where the hit lands, in the body's frame: the frame of the body's GLB and its cage
    /// (metres, +Y up), not the physics chassis'.
    pub point: DVec3,
    /// The direction the hit pushes the body at `point`, into the body (any length; it is
    /// normalised; a zero vector is ignored).
    pub inward: DVec3,
    /// The energy this body absorbed in this tick, J: its share of the kinetic energy the
    /// pair lost (`energy_shares`), or all of it against the fixed world.
    pub energy_j: f64,
    /// The width the contact engages across `inward`, m (clamped by `Crush::engaged_width_m`).
    pub width_m: f64,
}

/// One settled hit: the per-car damage record's entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dent {
    /// The hit's first contact, s.
    pub time_s: f64,
    /// The hit's centre in the body's frame (its contacts' energy-weighted mean), m.
    pub point: DVec3,
    /// The unit direction the dent pushes the body (the contacts' energy-weighted mean).
    pub inward: DVec3,
    /// The energy the body absorbed over the hit, J.
    pub energy_j: f64,
    /// The engaged width (the widest of its contacts, clamped), m.
    pub width_m: f64,
    /// The crush at the centre, m (`Crush::depth_m`, capped).
    pub depth_m: f64,
    /// The footprint radius across the hit, m (`Crush::radius_m`).
    pub radius_m: f64,
    /// How deep behind the face the body gives, m: the crush zone the dent compresses
    /// (`Crush::max_crush_m`, the deepest crush the class's tests measured, so never less than
    /// `depth_m`).
    pub zone_m: f64,
}

/// The deepest a dent is drawn, m (why: eo-app `agents/dents.rs`).
pub const DRAWN_DEPTH_M: f64 = 0.45;

/// The most of a dent's crush zone drawn as depth, along the car.
pub const DRAWN_CRUSH_FRACTION: f64 = 0.55;

/// The same from the side: the zone is a frontal test's, and a door is thinner than a front.
pub const DRAWN_SIDE_FRACTION: f64 = 0.35;

/// Past its share of the zone a dent still deepens with the energy the body took, by up to this
/// share of it, evenly between these energies (J): so a 45 mph hit looks worse than a 25 mph one
/// though both reach the share. An estimate, kept under what lets the inside show.
pub const DRAWN_ENERGY_SHARE: f64 = 0.15;
pub const DRAWN_ENERGY_J: [f64; 2] = [200_000.0, 450_000.0];

/// A front wheel bends where a hard hit reaches it: not at all under the first drawn depth (m),
/// fully from the second. Estimates: at a 0.22 m dent, a town-speed hit, the wheel leans some 9 deg.
pub const WHEEL_BEND_M: [f64; 2] = [0.08, 0.25];

/// How bent the wheel centred at `wheel` (model frame) is by `dents`, 0 to 1: by the deepest of
/// those that came at it, from ahead or from its own side.
pub fn wheel_bend(dents: &[Dent], wheel: DVec3) -> f64 {
    let [from, to] = WHEEL_BEND_M;
    dents
        .iter()
        .filter(|d| {
            let ahead = d.inward.z < -0.5 && d.point.z > wheel.z && d.point.x * wheel.x > -0.1;
            let beside = d.inward.x * wheel.x < -0.5 * wheel.x.abs() && (d.point.z - wheel.z).abs() < 0.6;
            d.energy_j > 0.0 && (ahead || beside)
        })
        .map(|d| ((drawn_depth(d) - from) / (to - from)).clamp(0.0, 1.0))
        .fold(0.0, f64::max)
}

/// The share of the zone behind the face that goes back whole, drawn: the skin and what sits
/// close behind it (the bumper's beam, the lamps' housings), which an even squeeze would press
/// through each other. The rest of the zone takes the squeeze.
pub const DRAWN_STACK_FRACTION: f64 = 0.25;

/// The share of its zone a dent is drawn deep at most, by how far it runs along the car.
fn drawn_fraction(d: &Dent) -> f64 {
    let along = d.inward.normalize_or_zero().z.powi(2);
    DRAWN_SIDE_FRACTION + (DRAWN_CRUSH_FRACTION - DRAWN_SIDE_FRACTION) * along
}

/// One dent's drawn depth: at most `DRAWN_DEPTH_M` and its share of its crush zone
/// (`DRAWN_CRUSH_FRACTION` along the car, `DRAWN_SIDE_FRACTION` across it).
pub fn drawn_depth(d: &Dent) -> f64 {
    // a skin of the moment (no energy) gives way as far as it was met
    if d.energy_j == 0.0 {
        return d.depth_m.min(DRAWN_DEPTH_M);
    }
    let zone = if d.zone_m.is_finite() && d.zone_m > 0.0 { d.zone_m * drawn_fraction(d) } else { 0.0 };
    let cap = DRAWN_DEPTH_M.min(zone);
    if d.depth_m <= cap || cap <= 0.0 {
        return d.depth_m.min(cap);
    }
    let [from, to] = DRAWN_ENERGY_J;
    let hard = ((d.energy_j - from) / (to - from)).clamp(0.0, 1.0);
    // eased in over the depth just past the cap, so no dent jumps
    let past = ((d.depth_m - cap) / (0.2 * cap)).clamp(0.0, 1.0);
    (cap * (1.0 + DRAWN_ENERGY_SHARE * hard * past)).min(d.depth_m).min(DRAWN_DEPTH_M)
}

#[derive(Clone, Copy, Debug)]
struct Hit {
    first_s: f64,
    energy_j: f64,
    weighted_point: DVec3,
    weighted_inward: DVec3,
    width_m: f64,
    anchor: DVec3,
}

/// One car's crash marks: the hits being gathered and the dents settled so far. Feed it every
/// tick's contacts (`contact`) and close the hits whose window has passed (`settle`).
#[derive(Clone, Debug)]
pub struct CrashMarks {
    crush: Crush,
    open: Vec<Hit>,
    dents: Vec<Dent>,
}

impl CrashMarks {
    pub fn new(crush: Crush) -> Self {
        Self { crush, open: vec![], dents: vec![] }
    }

    pub fn crush(&self) -> &Crush {
        &self.crush
    }

    /// Every settled dent, oldest first.
    pub fn dents(&self) -> &[Dent] {
        &self.dents
    }

    /// Whether a hit is still gathering contacts.
    pub fn gathering(&self) -> bool {
        !self.open.is_empty()
    }

    /// One tick's contact. It joins the open hit whose first contact lies within the wider of
    /// the two engaged widths and whose window has not passed, else opens a hit. A contact
    /// with no energy or no direction changes nothing.
    pub fn contact(&mut self, c: &Contact) {
        let inward = c.inward.normalize_or_zero();
        if !(c.energy_j > 0.0) || inward == DVec3::ZERO || !c.point.is_finite() || !c.time_s.is_finite() {
            return;
        }
        let width = self.crush.engaged_width_m(c.width_m);
        let joins = self
            .open
            .iter_mut()
            .filter(|h| c.time_s - h.first_s < SETTLE_S && h.anchor.distance(c.point) <= h.width_m.max(width))
            .min_by(|a, b| a.anchor.distance_squared(c.point).total_cmp(&b.anchor.distance_squared(c.point)));
        match joins {
            Some(h) => {
                h.energy_j += c.energy_j;
                h.weighted_point += c.point * c.energy_j;
                h.weighted_inward += inward * c.energy_j;
                h.width_m = h.width_m.max(width);
            }
            None => self.open.push(Hit {
                first_s: c.time_s,
                energy_j: c.energy_j,
                weighted_point: c.point * c.energy_j,
                weighted_inward: inward * c.energy_j,
                width_m: width,
                anchor: c.point,
            }),
        }
    }

    /// The dents the hits still gathering have made so far, oldest first.
    pub fn growing(&self) -> impl Iterator<Item = Dent> + '_ {
        self.open.iter().filter_map(|h| self.dent(h))
    }

    /// What a hit leaves: None under the no-crush energy.
    fn dent(&self, h: &Hit) -> Option<Dent> {
        let depth = self.crush.depth_m(h.energy_j, h.width_m);
        let inward = h.weighted_inward.normalize_or_zero();
        (depth > 0.0 && inward != DVec3::ZERO).then(|| Dent {
            time_s: h.first_s,
            point: h.weighted_point / h.energy_j,
            inward,
            energy_j: h.energy_j,
            width_m: h.width_m,
            depth_m: depth,
            radius_m: self.crush.radius_m(h.width_m),
            zone_m: self.crush.max_crush_m,
        })
    }

    /// Close every hit whose window (`SETTLE_S` from its first contact) has passed by `now_s`.
    /// Each closes once: under the no-crush energy it is dropped and leaves nothing; over it,
    /// it becomes a dent. Returns the dents this call added, oldest first.
    pub fn settle(&mut self, now_s: f64) -> &[Dent] {
        let before = self.dents.len();
        let mut closing: Vec<Hit> = vec![];
        self.open.retain(|h| {
            let done = now_s - h.first_s >= SETTLE_S;
            if done {
                closing.push(*h);
            }
            !done
        });
        closing.sort_by(|a, b| a.first_s.total_cmp(&b.first_s));
        for h in closing {
            let dent = self.dent(&h);
            self.dents.extend(dent);
        }
        &self.dents[before..]
    }
}

/// The falloff across a hit at `t` = distance from its axis over its footprint radius.
fn falloff(t: f64) -> f64 {
    if t >= 1.0 {
        0.0
    } else {
        let q = 1.0 - t * t;
        q * q
    }
}

/// How unevenly fronts fold: one standard deviation of each, as a share of the mean crush. All
/// zero: every dent is the same smooth dish. Measured on the class's barrier tests
/// (`vehicle/all` `crash_uneven`), whose mean profile is that dish.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Uneven {
    /// More on one side than the other: at the edge of the engaged width.
    pub lean: f64,
    /// Flatter or deeper in the middle.
    pub bow: f64,
    /// Each of the six points a test measures, on its own.
    pub point: f64,
}

/// One dent's own way of folding, across the engaged width from -1 to 1.
struct Folds {
    lean: f64,
    bow: f64,
    points: [f64; 6],
    /// The dish at the edge of the width, and its mean over the six points.
    edge: f64,
    mean: f64,
    /// The deepest of it all, so that a dent stays as deep as its crush.
    top: f64,
}

impl Folds {
    /// The same for the same hit, however far it has folded.
    fn of(uneven: &Uneven, d: &Dent) -> Self {
        let n = d.inward.to_array();
        let way = (0..3).fold(0, |a, k| if n[k].abs() > n[a].abs() { k } else { a });
        let mut seed = d.time_s.to_bits() ^ (way as u64 * 2 + u64::from(n[way] < 0.0)) << 1;
        // splitmix64; twelve of them in 0 to 1 less 6 have a deviation of 1.
        let mut draw = || {
            let one = |seed: &mut u64| {
                *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let z = (*seed ^ *seed >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ z >> 31) >> 11) as f64 / (1u64 << 53) as f64
            };
            ((0..12).map(|_| one(&mut seed)).sum::<f64>() - 6.0).clamp(-2.0, 2.0)
        };
        let half = 0.5 * d.width_m / d.radius_m;
        let mut f = Self { lean: uneven.lean * draw(), bow: uneven.bow * draw(), points: std::array::from_fn(|_| uneven.point * draw()), edge: falloff(half), mean: 0.0, top: 1.0 };
        f.mean = SIX.map(|x| falloff(x * half)).iter().sum::<f64>() / 6.0;
        f.top = (-20..=20).map(|k| f64::from(k) / 20.0).map(|x| f.at(x, falloff(x * half))).fold(f64::MIN_POSITIVE, f64::max);
        f
    }

    /// The share of the depth at `x`, where the dish has `dish`.
    fn at(&self, x: f64, dish: f64) -> f64 {
        let x = x.clamp(-1.0, 1.0);
        let along = (x + 1.0) * 2.5;
        let k = (along as usize).min(4);
        let point = self.points[k] + (self.points[k + 1] - self.points[k]) * (along - k as f64);
        // The bow of a profile measured at six points has a mean of 0 over them.
        let own = self.lean * x + self.bow * (x * x - 7.0 / 15.0) + point;
        ((dish + self.mean * own * (dish / self.edge).min(1.0)) / self.top).max(0.0)
    }
}

/// Where a barrier test measures the crush, over half the engaged width.
const SIX: [f64; 6] = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0];

/// How far up and down a level hit reaches, however narrow, m: as far as a barrier's over a
/// sedan's whole width does (`Crush::radius_m`). A pole, a wall and another car are taller than
/// the bumper, so the bonnet's edge goes back with it. An estimate: the record keeps no height.
const TALL_M: f64 = 1.5;

/// How far each cage point moves for a body's dents, in the cage's frame (metres), from the
/// cage's rest points. Dents apply in record order. A dent compresses its crush zone along its
/// direction: the cage's outermost point near the dent's axis marks the body's face there;
/// the face goes back by the dent's depth (with the falloff across the hit), and every point
/// within the zone (`Dent::zone_m`) behind the face goes back in proportion, less the deeper
/// it lies, so the zone shortens evenly and no point passes another. Points behind the zone,
/// or outside the footprint, stay. Pressing the zone rather than flattening the front onto the
/// depth keeps the move smooth across neighbouring cage points, which the vertices' weights
/// average. A point only ever moves inward: a dent that would press a point no further along
/// its direction than it already is leaves it, so the same hit twice, or a smaller one after
/// it, changes nothing.
pub fn cage_offsets(rest: &[[f32; 3]], dents: &[Dent]) -> Vec<[f32; 3]> {
    folded_offsets(rest, dents, &Uneven::default())
}

/// [`cage_offsets`], each dent folded its own way.
pub fn folded_offsets(rest: &[[f32; 3]], dents: &[Dent], uneven: &Uneven) -> Vec<[f32; 3]> {
    pressed(rest, dents, uneven, 0.0)
}

/// [`folded_offsets`] as drawn: each dent at its `drawn_depth`, the first
/// `DRAWN_STACK_FRACTION` of its zone going back whole.
pub fn drawn_offsets(rest: &[[f32; 3]], dents: &[Dent], uneven: &Uneven) -> Vec<[f32; 3]> {
    let drawn: Vec<Dent> = dents.iter().map(|d| Dent { depth_m: drawn_depth(d), ..*d }).collect();
    pressed(rest, &drawn, uneven, DRAWN_STACK_FRACTION)
}

fn pressed(rest: &[[f32; 3]], dents: &[Dent], uneven: &Uneven, stack: f64) -> Vec<[f32; 3]> {
    let pts: Vec<DVec3> = rest.iter().map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).collect();
    let mut moved = vec![DVec3::ZERO; pts.len()];
    for d in dents {
        let n = d.inward.normalize_or_zero();
        if n == DVec3::ZERO || !(d.depth_m > 0.0) || !(d.radius_m > 0.0) {
            continue;
        }
        // a skin is flat across what met it
        let skin = d.energy_j == 0.0;
        let folds = (!skin && *uneven != Uneven::default()).then(|| Folds::of(uneven, d));
        let level = DVec3::Y.cross(n).normalize_or(DVec3::X);
        let squeeze = if folds.is_some() && n.y.abs() < 0.7 { (d.radius_m / TALL_M).min(1.0) } else { 1.0 };
        // Each point's depth behind the dent's centre along its direction, and distance from its axis.
        let geo: Vec<(f64, f64)> = pts
            .iter()
            .map(|p| {
                let rel = *p - d.point;
                let along = rel.dot(n);
                let off = rel - n * along;
                (along, if squeeze < 1.0 { off.dot(level).hypot(off.dot(n.cross(level)) * squeeze) } else { off.length() })
            })
            .collect();
        let Some(face) = geo.iter().filter(|(_, across)| *across < d.radius_m).map(|(along, _)| *along).min_by(f64::total_cmp) else {
            continue;
        };
        let zone = d.zone_m.max(d.depth_m);
        let whole = stack * zone;
        for ((m, (along, across)), p) in moved.iter_mut().zip(&geo).zip(&pts) {
            let behind = along - face;
            let dish = if skin { falloff((across / d.radius_m - 0.8).max(0.0) / 0.2) } else { falloff(across / d.radius_m) };
            let share = folds.as_ref().map_or(dish, |f| f.at((*p - d.point).dot(level) / (0.5 * d.width_m), dish));
            let target = if behind < zone { d.depth_m * share * (1.0 - (behind - whole).max(0.0) / (zone - whole)) } else { 0.0 };
            let now = m.dot(n);
            if target > now {
                *m += n * (target - now);
            }
        }
    }
    moved.iter().map(|m| [m.x as f32, m.y as f32, m.z as f32]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test values, not data: a stiffness of the order of a sedan's.
    fn crush() -> Crush {
        Crush { a_n_per_m: 40_000.0, b_n_per_m2: 600_000.0, max_crush_m: 0.6, full_width_m: 1.5, edge_ratio: 0.6 }
    }

    fn hit(t: f64, x: f64, energy: f64) -> Contact {
        Contact { time_s: t, point: DVec3::new(x, 0.5, 2.3), inward: DVec3::NEG_Z, energy_j: energy, width_m: 0.5 }
    }

    /// A flat front, dented by a barrier over its whole width.
    fn front(time_s: f64, uneven: &Uneven) -> Vec<f64> {
        let rest: Vec<[f32; 3]> = (0..=40).map(|k| [k as f32 * 0.05 - 1.0, 0.5, 2.3]).collect();
        let c = crush();
        let dent = Dent { time_s, point: DVec3::new(0.0, 0.5, 2.3), inward: DVec3::NEG_Z, energy_j: 1.0, width_m: 1.5, depth_m: 0.3, radius_m: c.radius_m(1.5), zone_m: 0.6 };
        folded_offsets(&rest, &[dent], uneven).iter().map(|o| -f64::from(o[2])).collect()
    }

    #[test]
    fn crash_marks_no_two_hits_fold_alike_and_together_they_fold_as_the_tests_did() {
        let uneven = Uneven { lean: 0.075, bow: 0.173, point: 0.072 };
        let even = front(1.0, &Uneven::default());
        assert_eq!(front(1.0, &uneven), front(1.0, &uneven), "one hit has one shape");
        assert_ne!(front(1.0, &uneven), front(2.0, &uneven));
        // The six points of 2,000 hits over their own mean, as a test's are read
        // (fit_crush.py --uneven: as fitted, 0.087 and 0.188).
        let at = |f: &[f64], x: f64| {
            let k = (x * 0.75 + 1.0) / 0.05;
            let i = k as usize;
            f[i] + (f[i + 1] - f[i]) * (k - i as f64)
        };
        let own = |f: &[f64]| {
            let c = SIX.map(|x| at(f, x));
            let mean = c.iter().sum::<f64>() / 6.0;
            c.map(|c| c / mean)
        };
        let dish = own(&even);
        let (mut leans, mut bows, mut sums) = (vec![], vec![], [0.0; 6]);
        for hit in 0..2000 {
            let f = front(f64::from(hit) / 60.0, &uneven);
            let deepest = f.iter().copied().fold(0.0, f64::max);
            assert!((0.27..0.301).contains(&deepest), "hit {hit} is {deepest} m deep, 0.3 m was folded");
            assert!(f.iter().all(|m| *m >= 0.0), "hit {hit} bulges out");
            let off: Vec<f64> = own(&f).iter().zip(&dish).map(|(a, b)| a - b).collect();
            let fit = |g: [f64; 6]| off.iter().zip(&g).map(|(o, g)| o * g).sum::<f64>() / g.iter().map(|g| g * g).sum::<f64>();
            leans.push(fit(SIX));
            bows.push(fit(SIX.map(|x| x * x - 7.0 / 15.0)));
            sums.iter_mut().zip(own(&f)).for_each(|(s, c)| *s += c / 2000.0);
        }
        let deviation = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
        println!("lean {:.3}, bow {:.3}, mean {sums:.3?} for {dish:.3?}", deviation(&leans), deviation(&bows));
        assert!((deviation(&leans) - 0.087).abs() < 0.02 && (deviation(&bows) - 0.188).abs() < 0.04);
        assert!(sums.iter().zip(&dish).all(|(a, b)| (a - b).abs() < 0.03), "{sums:?} {dish:?}");
    }

    #[test]
    fn crash_marks_a_pole_dents_the_bonnet_edge_with_the_bumper_and_nothing_beside_it() {
        let c = crush();
        let radius_m = c.radius_m(0.3);
        let pole = Dent { time_s: 3.0, point: DVec3::new(0.0, 0.45, 2.3), inward: DVec3::NEG_Z, energy_j: 1.0, width_m: 0.3, depth_m: 0.5, radius_m, zone_m: 0.6 };
        let at = [[0.0, 0.45, 2.3], [0.0, 0.95, 2.3], [radius_m as f32 + 0.05, 0.95, 2.3], [-(radius_m as f32) - 0.05, 0.45, 2.3]];
        let back = |uneven: &Uneven| folded_offsets(&at, &[pole], uneven).iter().map(|o| -o[2]).collect::<Vec<_>>();
        let b = back(&Uneven { lean: 0.075, bow: 0.173, point: 0.072 });
        assert!(b[0] > 0.35 && b[1] > 0.7 * b[0] && b[1] <= b[0] && b[2] == 0.0 && b[3] == 0.0, "{b:?}");
        // Off, the round dish of before.
        assert_eq!(back(&Uneven::default())[1], 0.0);
        // A roof is hit from above: no way is up.
        let roof = Dent { point: DVec3::ZERO, inward: DVec3::NEG_Y, ..pole };
        let far = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.6], [0.6, 0.0, 0.0]];
        assert!(folded_offsets(&far, &[roof], &Uneven { lean: 0.0, bow: 0.1, point: 0.0 })[1..].iter().all(|o| *o == [0.0; 3]));
    }

    #[test]
    fn crash_marks_depth_is_zero_up_to_the_no_crush_energy() {
        let c = crush();
        for w in [0.1, 0.3, 1.0, 1.5, 3.0] {
            let e0 = c.no_crush_energy_j(w);
            assert!(e0 > 0.0);
            assert_eq!(c.depth_m(e0, w), 0.0, "width {w}");
            assert_eq!(c.depth_m(0.5 * e0, w), 0.0);
            assert_eq!(c.depth_m(-1.0, w), 0.0);
            assert!(c.depth_m(e0 * 1.01, w) > 0.0);
        }
        // Campbell's no-crush energy: w A^2 / 2B over the engaged width.
        assert!((c.no_crush_energy_j(1.0) - 1.0 * 40_000.0f64.powi(2) / 1.2e6).abs() < 1e-9);
        assert_eq!(c.no_crush_energy_j(10.0), c.no_crush_energy_j(1.5), "never wider than the class's full width");
        assert_eq!(c.no_crush_energy_j(0.01), c.no_crush_energy_j(MIN_WIDTH_M));
    }

    #[test]
    fn crash_marks_depth_grows_with_energy_up_to_the_cap() {
        let c = crush();
        let mut last = 0.0;
        for k in 1..400 {
            let e = c.no_crush_energy_j(1.0) + k as f64 * 2_000.0;
            let d = c.depth_m(e, 1.0);
            assert!(d >= last && d <= c.max_crush_m, "energy {e}: {d} after {last}");
            last = d;
        }
        assert_eq!(c.depth_m(1e12, 1.0), c.max_crush_m);
        // A narrower hit of the same energy crushes deeper.
        let e = c.no_crush_energy_j(1.5) + 40_000.0;
        assert!(c.depth_m(e, 0.5) > c.depth_m(e, 1.5));
    }

    #[test]
    fn crash_marks_energy_and_depth_invert_each_other() {
        let c = crush();
        for w in [0.254, 0.6, 1.5] {
            for d in [0.001, 0.05, 0.2, 0.45] {
                let e = c.energy_j(d, w);
                assert!((c.depth_m(e, w) - d).abs() < 1e-9, "width {w} depth {d}");
            }
        }
    }

    #[test]
    fn crash_marks_a_flat_profile_is_campbells_energy() {
        // edge ratio near 1: the profile is near flat, and the energy is w (A C + B C^2/2 + A^2/2B).
        let c = Crush { edge_ratio: 0.9999, ..crush() };
        let flat = Crush { edge_ratio: EDGE_RATIO_RANGE.1, ..crush() };
        assert_eq!(c.energy_j(0.3, 1.0), flat.energy_j(0.3, 1.0), "the ratio is clamped");
        let (a, b, w, d) = (40_000.0, 600_000.0, 1.0, 0.3);
        let campbell = w * (a * d + b * d * d / 2.0 + a * a / (2.0 * b));
        let e = flat.energy_j(d, w);
        // At the clamp (0.95) the edges still crush 95 % as deep as the centre.
        assert!(e < campbell && e > 0.95 * campbell, "{e} against {campbell}");
        // And the profile integrals approach the flat one as the ratio rises.
        let rel = |r: f64| (Crush { edge_ratio: r, ..crush() }.energy_j(d, w) - campbell).abs() / campbell;
        assert!(rel(0.9) < rel(0.7) && rel(0.7) < rel(0.5));
    }

    #[test]
    fn crash_marks_energy_shares_follow_stiffness_and_width() {
        let soft = crush();
        let stiff = Crush { b_n_per_m2: 1_200_000.0, ..crush() };
        let [a, b] = energy_shares(9_000.0, &soft, 1.0, &stiff, 1.0);
        assert!((a + b - 9_000.0).abs() < 1e-9);
        assert!((a - 6_000.0).abs() < 1e-9, "the softer body takes twice the stiffer's share: {a}");
        let [s1, s2] = energy_shares(9_000.0, &soft, 1.0, &soft, 1.0);
        assert!((s1 - s2).abs() < 1e-9);
        assert_eq!(energy_shares(-5.0, &soft, 1.0, &stiff, 1.0), [0.0, 0.0]);
    }

    #[test]
    fn crash_marks_contacts_in_one_window_settle_as_one_dent() {
        let c = crush();
        let mut marks = CrashMarks::new(c);
        let tick = 1.0 / 60.0;
        let per_tick = c.no_crush_energy_j(0.5) / 3.0;
        // Twelve ticks of one hit, a little scatter in place: one dent, its energy the sum.
        for k in 0..12 {
            marks.contact(&hit(10.0 + k as f64 * tick, 0.6 + 0.01 * (k % 3) as f64, per_tick));
        }
        assert!(marks.gathering());
        assert!(marks.settle(10.5).is_empty(), "still inside the window");
        let new = marks.settle(10.0 + SETTLE_S).to_vec();
        assert_eq!(new.len(), 1);
        let d = new[0];
        assert!((d.energy_j - 12.0 * per_tick).abs() < 1e-6);
        assert!((d.depth_m - c.depth_m(12.0 * per_tick, 0.5)).abs() < 1e-12);
        assert!(d.depth_m > 0.0 && d.time_s == 10.0 && d.inward == DVec3::NEG_Z);
        assert!((d.point.x - 0.61).abs() < 0.011);
        // It settles once.
        assert!(marks.settle(20.0).is_empty());
        assert_eq!(marks.dents().len(), 1);
        assert!(!marks.gathering());
    }

    #[test]
    fn crash_marks_nudges_and_kerb_strikes_never_add_up() {
        let c = crush();
        let mut marks = CrashMarks::new(c);
        let e0 = c.no_crush_energy_j(0.5);
        // A thousand kerb strikes and nudges, each under the no-crush energy, at one spot.
        for k in 0..1000 {
            let t = k as f64 * 2.0;
            marks.contact(&hit(t, 0.6, 0.9 * e0));
            marks.settle(t + SETTLE_S);
        }
        // A slow push held for a minute: a trickle every tick, under the no-crush energy per window.
        let tick = 1.0 / 60.0;
        for k in 0..3600 {
            let t = 3000.0 + k as f64 * tick;
            marks.contact(&hit(t, 0.6, 0.9 * e0 / 60.0));
            marks.settle(t);
        }
        marks.settle(1e6);
        assert!(marks.dents().is_empty(), "{:?}", marks.dents().first());
        assert!(!marks.gathering());
        // One real hit after all that is judged on its own energy alone.
        marks.contact(&hit(1e6 + 1.0, 0.6, 2.0 * e0));
        let d = marks.settle(1e6 + 1.0 + SETTLE_S).to_vec();
        assert_eq!(d.len(), 1);
        assert!((d[0].depth_m - c.depth_m(2.0 * e0, 0.5)).abs() < 1e-12);
    }

    #[test]
    fn crash_marks_separate_places_and_times_are_separate_hits() {
        let c = crush();
        let mut marks = CrashMarks::new(c);
        let e = 3.0 * c.no_crush_energy_j(0.5);
        marks.contact(&hit(0.0, 0.6, e)); // front left
        marks.contact(&hit(0.0, -0.6, e)); // front right, 1.2 m away: another hit
        marks.contact(&hit(1.5, 0.6, e)); // the same place after the window: another hit
        marks.settle(1.2);
        assert_eq!(marks.dents().len(), 2);
        marks.settle(3.0);
        assert_eq!(marks.dents().len(), 3);
        // A contact with no energy or no direction opens nothing.
        marks.contact(&Contact { energy_j: 0.0, ..hit(5.0, 0.0, 1.0) });
        marks.contact(&Contact { inward: DVec3::ZERO, ..hit(5.0, 0.0, e) });
        marks.contact(&Contact { energy_j: f64::NAN, ..hit(5.0, 0.0, e) });
        assert!(!marks.gathering());
    }

    /// A box cage 4.6 x 1.4 x 1.8 m (length along z, nose at +z), points every 0.1 m on its faces.
    fn box_cage() -> Vec<[f32; 3]> {
        let mut out = vec![];
        let (nx, ny, nz) = (18, 14, 46);
        for i in 0..=nx {
            for j in 0..=ny {
                for k in 0..=nz {
                    if i == 0 || i == nx || j == 0 || j == ny || k == 0 || k == nz {
                        out.push([-0.9 + 0.1 * i as f32, 0.1 * j as f32, -2.3 + 0.1 * k as f32]);
                    }
                }
            }
        }
        out
    }

    fn dent_at(point: DVec3, inward: DVec3, depth: f64, radius: f64) -> Dent {
        Dent { time_s: 0.0, point, inward, energy_j: 1.0, width_m: 0.5, depth_m: depth, radius_m: radius, zone_m: 0.6 }
    }

    #[test]
    fn crash_marks_the_crush_zone_shortens_evenly() {
        // Points on the dent's axis, 5 cm apart from the face back past the zone.
        let line: Vec<[f32; 3]> = (0..20).map(|k| [0.0, 0.5, 2.3 - 0.05 * k as f32]).collect();
        let d = dent_at(DVec3::new(0.0, 0.5, 2.3), DVec3::NEG_Z, 0.4, 0.6);
        let moved = cage_offsets(&line, &[d]);
        let z: Vec<f64> = line.iter().zip(&moved).map(|(p, m)| (p[2] + m[2]) as f64).collect();
        // The face goes back by the depth; behind the zone nothing moves; between, the zone
        // shortens from 0.6 m to 0.2 m evenly, every point keeping its place in the order.
        assert!((z[0] - (2.3 - 0.4)).abs() < 1e-6, "{}", z[0]);
        for k in 12..20 {
            assert_eq!(moved[k], [0.0; 3], "{k}");
        }
        for k in 0..12 {
            let behind = 0.05 * k as f64;
            assert!((moved[k][2] as f64 + 0.4 * (1.0 - behind / 0.6)).abs() < 1e-6, "{k}");
        }
        assert!(z.windows(2).all(|w| w[1] < w[0]), "{z:?}");
        // A dent as deep as its zone flattens the zone onto the back of it, and no further.
        let full = cage_offsets(&line, &[Dent { depth_m: 0.6, ..d }]);
        assert!(line.iter().zip(&full).all(|(p, m)| p[2] + m[2] >= p[2].min(2.3 - 0.6) - 1e-5));
    }

    /// As drawn, the skin and what sits close behind it go back together, the rest of the zone is
    /// squeezed, and no point passes another, for a hit from the front and from the side.
    #[test]
    fn crash_marks_a_drawn_dent_takes_the_near_parts_with_the_skin() {
        for (point, inward) in [(DVec3::new(0.0, 0.5, 2.3), DVec3::NEG_Z), (DVec3::new(0.9, 0.5, 0.0), DVec3::NEG_X)] {
            let line: Vec<[f32; 3]> = (0..70).map(|k| (point + inward * (0.01 * k as f64)).as_vec3().to_array()).collect();
            let d = dent_at(point, inward, 0.55, 0.6);
            let deep = drawn_depth(&d);
            let share = if inward.z == 0.0 { DRAWN_SIDE_FRACTION } else { DRAWN_CRUSH_FRACTION };
            assert!((deep - share * d.zone_m).abs() < 1e-9, "{deep}");
            let back: Vec<f64> = drawn_offsets(&line, &[d], &Uneven::default()).iter().map(|m| DVec3::from(m.map(f64::from)).dot(inward)).collect();
            let whole = (DRAWN_STACK_FRACTION * d.zone_m / 0.01) as usize;
            assert!(back[..whole].iter().all(|b| (b - deep).abs() < 1e-6), "{back:?}");
            assert!(back[60..].iter().all(|b| b.abs() < 1e-6), "{back:?}");
            let at: Vec<f64> = back.iter().enumerate().map(|(k, b)| 0.01 * k as f64 + b).collect();
            assert!(at.windows(2).all(|w| w[1] > w[0] + 1e-4), "{at:?}");
        }
        // half way round, half way between the two shares
        let slant = dent_at(DVec3::ZERO, DVec3::new(-1.0, 0.0, -1.0), 0.55, 0.6);
        assert!((drawn_depth(&slant) - 0.5 * (DRAWN_SIDE_FRACTION + DRAWN_CRUSH_FRACTION) * 0.6).abs() < 1e-9);
    }

    #[test]
    fn crash_marks_cage_moves_inward_only_and_stays_local() {
        let cage = box_cage();
        let n = DVec3::new(-0.5, 0.0, -1.0).normalize();
        let corner = DVec3::new(0.8, 0.5, 2.3);
        let d = dent_at(corner, n, 0.2, 0.4);
        let moved = cage_offsets(&cage, &[d]);
        assert_eq!(moved.len(), cage.len());
        let mut any = 0;
        for (p, m) in cage.iter().zip(&moved) {
            let p = DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
            let m = DVec3::new(m[0] as f64, m[1] as f64, m[2] as f64);
            // Along the hit only, inward only, never past the depth.
            assert!((m - n * m.dot(n)).length() < 1e-6 && m.dot(n) >= 0.0 && m.dot(n) <= 0.2 + 1e-6);
            if m.length() > 0.0 {
                any += 1;
                let rel = p - corner;
                assert!((rel - n * rel.dot(n)).length() < 0.4, "outside the footprint: {p}");
            }
            // The rear half and the far side never move.
            if p.z < 0.0 || p.x < -0.2 {
                assert_eq!(m, DVec3::ZERO, "{p}");
            }
        }
        assert!(any > 0);
        // No dents, or a dent of no depth: nothing moves.
        assert!(cage_offsets(&cage, &[]).iter().all(|m| *m == [0.0; 3]));
        assert!(cage_offsets(&cage, &[Dent { depth_m: 0.0, ..d }]).iter().all(|m| *m == [0.0; 3]));
    }

    #[test]
    fn crash_marks_the_same_hit_twice_does_not_deepen() {
        let cage = box_cage();
        let d = dent_at(DVec3::new(0.0, 0.5, 2.3), DVec3::NEG_Z, 0.15, 0.6);
        let once = cage_offsets(&cage, &[d]);
        assert_eq!(cage_offsets(&cage, &[d, d]), once);
        assert_eq!(cage_offsets(&cage, &[d, Dent { depth_m: 0.05, ..d }]), once, "a smaller hit after it");
        let deeper = cage_offsets(&cage, &[d, Dent { depth_m: 0.3, ..d }]);
        assert_eq!(deeper, cage_offsets(&cage, &[Dent { depth_m: 0.3, ..d }]), "a deeper one presses to its own depth");
        // The face is pressed by the depth at the centre.
        let centre = cage.iter().position(|p| p[0].abs() < 1e-5 && (p[1] - 0.5).abs() < 1e-5 && (p[2] - 2.3).abs() < 1e-5).unwrap();
        assert!((once[centre][2] + 0.15).abs() < 1e-6, "{:?}", once[centre]);
    }

    #[test]
    fn crash_marks_settled_dents_drive_the_cage() {
        let c = crush();
        let mut marks = CrashMarks::new(c);
        let e = c.energy_j(0.2, 0.5);
        marks.contact(&Contact { time_s: 0.0, point: DVec3::new(0.8, 0.5, 2.3), inward: DVec3::new(-0.5, 0.0, -1.0), energy_j: e, width_m: 0.5 });
        marks.settle(SETTLE_S);
        let d = marks.dents()[0];
        assert!((d.depth_m - 0.2).abs() < 1e-9 && (d.radius_m - c.radius_m(0.5)).abs() < 1e-12);
        let moved = cage_offsets(&box_cage(), marks.dents());
        let deepest = moved.iter().map(|m| DVec3::new(m[0] as f64, m[1] as f64, m[2] as f64).length()).fold(0.0, f64::max);
        assert!(deepest > 0.15 && deepest <= 0.2 + 1e-6, "{deepest}");
    }

    const MODELS: [TrafficModel; 19] = [
        TrafficModel::Road(VehicleModel::CatalogueSedan),
        TrafficModel::Road(VehicleModel::Sedan),
        TrafficModel::Road(VehicleModel::Hatchback),
        TrafficModel::Road(VehicleModel::DeliveryVan),
        TrafficModel::Road(VehicleModel::EmeraldLuxe),
        TrafficModel::Road(VehicleModel::MetroSport),
        TrafficModel::Road(VehicleModel::LocalCoupe),
        TrafficModel::Wagon,
        TrafficModel::Coupe,
        TrafficModel::MidEngineCoupe,
        TrafficModel::CompactSuv,
        TrafficModel::FullSizeSuv,
        TrafficModel::Minivan,
        TrafficModel::Pickup,
        TrafficModel::Taxi,
        TrafficModel::PatrolSedan,
        TrafficModel::PatrolSuv,
        TrafficModel::BoxTruck,
        TrafficModel::CityBus,
    ];

    #[test]
    fn crash_marks_table_covers_every_fleet_body() {
        let table = crush_table();
        // The bumper standard's 2.5 mph.
        assert!((table.b0_m_per_s - 2.5 * 0.447_04).abs() < 1e-3, "{}", table.b0_m_per_s);
        for model in MODELS {
            let row = &table.classes[crush_class(model)];
            let c = Crush::for_model(model);
            assert!(c.a_n_per_m > 0.0 && c.b_n_per_m2 > 0.0 && c.max_crush_m > 0.0 && c.full_width_m > 0.0, "{model:?}");
            assert!(c.edge_ratio > 0.0 && c.edge_ratio < 1.0, "{model:?}");
            assert!(!row.sources.is_empty(), "{model:?} has no source");
            match row.status.as_str() {
                "measured" => assert!(row.sources.iter().all(|s| s.starts_with("NHTSA test ")) && row.max_crush_p10_p90_m.is_some(), "{model:?}"),
                "estimate" => {}
                other => panic!("{model:?}: status {other}"),
            }
            // The table's b0 holds for every row: A / B = b0 / b1 at any mass.
            let b1 = row.b_n_per_m2 / row.a_n_per_m * table.b0_m_per_s;
            assert!(((c.a_n_per_m / c.b_n_per_m2) * b1 - table.b0_m_per_s).abs() < 1e-6, "{model:?}");
        }
        // The three bodies without a barrier test are labelled estimates.
        for model in [TrafficModel::MidEngineCoupe, TrafficModel::BoxTruck, TrafficModel::CityBus] {
            assert_eq!(table.classes[crush_class(model)].status, "estimate", "{model:?}");
        }
        for name in ["sedan", "hatchback", "coupe", "wagon", "minivan", "pickup", "van", "compactSuv", "midSuv", "fullSizeSuv"] {
            assert_eq!(table.classes[name].status, "measured", "{name}");
        }
    }

    #[test]
    fn crash_marks_ncap_barrier_hit_lands_in_the_measured_crush() {
        // A 56 km/h full-width barrier hit at the class's own mass: the dent's centre lands inside
        // the class's measured maximum crush, 10th to 90th percentile.
        let v = 56.3 / 3.6;
        for (name, row) in &crush_table().classes {
            let Some([p10, p90]) = row.max_crush_p10_p90_m else { continue };
            let c = row.crush();
            let depth = c.depth_m(0.5 * row.test_mass_kg * v * v, c.full_width_m);
            assert!(depth >= p10 && depth <= p90, "{name}: {depth:.3} m outside {p10:.3}..{p90:.3}");
        }
        // Across the full width, b0 (the bumper standard's 2.5 mph) is the gate: just under it
        // leaves no dent, just over it leaves one (the table's 4 significant figures apart).
        let b0 = crush_table().b0_m_per_s;
        for model in MODELS {
            let c = Crush::for_model(model);
            let m = model.reference().mass_kg;
            assert_eq!(c.depth_m(0.5 * m * (0.995 * b0).powi(2), c.full_width_m), 0.0, "{model:?}");
            assert!(c.depth_m(0.5 * m * (1.005 * b0).powi(2), c.full_width_m) > 0.0, "{model:?}");
        }
    }

    #[test]
    fn crash_marks_heavier_bodies_crush_no_deeper_at_one_speed() {
        // Mass rescales A and B together: the same barrier speed gives the same depth.
        let sedan = &crush_table().classes["sedan"];
        let light = sedan.crush();
        let heavy = light.at_mass(sedan.test_mass_kg, 2.0 * sedan.test_mass_kg);
        let v: f64 = 40.0 / 3.6;
        let e = |m: f64| 0.5 * m * v * v;
        let (d1, d2) = (light.depth_m(e(sedan.test_mass_kg), 1.0), heavy.depth_m(e(2.0 * sedan.test_mass_kg), 1.0));
        assert!((d1 - d2).abs() < 1e-9 && d1 > 0.0, "{d1} {d2}");
    }
}

#[cfg(test)]
mod wheel_tests {
    use super::*;

    #[test]
    fn a_hard_hit_bends_the_front_wheel_it_reaches() {
        let dent = |point: DVec3, inward: DVec3, depth: f64| Dent { time_s: 0.0, point, inward, energy_j: 4e4, width_m: 0.8, depth_m: depth, radius_m: 1.0, zone_m: 0.74 };
        let (left, right) = (DVec3::new(0.8, 0.33, 1.4), DVec3::new(-0.8, 0.33, 1.4));
        let parking = [dent(DVec3::new(0.0, 0.5, 2.4), DVec3::NEG_Z, 0.05)];
        assert_eq!(wheel_bend(&parking, left), 0.0);
        let offset = [dent(DVec3::new(0.6, 0.5, 2.4), DVec3::NEG_Z, 0.7)];
        assert!(wheel_bend(&offset, left) > 0.9 && wheel_bend(&offset, right) == 0.0);
        let rear = [dent(DVec3::new(0.0, 0.5, -2.4), DVec3::Z, 0.7)];
        assert_eq!(wheel_bend(&rear, left), 0.0);
        let side = [dent(DVec3::new(-0.9, 0.5, 1.4), DVec3::X, 0.7)];
        assert!(wheel_bend(&side, right) > 0.0 && wheel_bend(&side, left) == 0.0);
    }
}
