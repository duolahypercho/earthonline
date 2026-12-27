//! A car as the shared systems see it: its profile (eo-data vehicle_profile.rs) over what its
//! model's nodes say. Seats, steering wheel, pedals, mirrors, dials, doors with their hinges and
//! lamps come from the GLB; a profile value stands over them. [`of`] gives the running game's
//! car, [`Rig::build`] reads any file (the check command).
//!
//! Space: the body's own, metres. +x left (the driver's side), +y up, +z nose, ground y = 0.

use crate::automotive::blender_slot;
use crate::library::Library;
use anyhow::{Context, Result};
use eo_data::vehicle_profile::{Kind, OpeningKind, Profile};
use glam::{Mat4, Quat, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The driver's eye over and behind the seat anchor, and an upright cab's (`car/cockpit` in
/// eo-assets data/settings.json and eo-app play/drive_eye.rs have the same numbers).
const EYE_UP_M: f32 = 0.635;
const EYE_BACK_M: f32 = 0.12;
const UPRIGHT_SEAT_M: f32 = 1.0;
const UPRIGHT_BACK_M: f32 = 0.02;
/// The usual "9 and 3" grip rides 0.2 rad high (wheel_grip.rs), as clock hours.
const GRIP_HIGH_HOURS: f32 = 0.2 * 6.0 / std::f32::consts::PI;
/// A hand this far from the nearest rim vertex is off the wheel.
const GRIP_REACH_M: f32 = 0.04;
/// Room the eye needs under whatever is over it.
const HEADROOM_M: f32 = 0.05;

/// One primitive of the model, in body space.
pub struct Prim {
    pub node: usize,
    /// The material name with a `:2` or `@preset` taken off: the role.
    pub role: String,
    pub material: String,
    pub positions: Vec<Vec3>,
    pub indices: Vec<u32>,
}

pub struct Node {
    pub name: String,
    pub parent: Option<usize>,
    pub world: Mat4,
    pub extras: serde_json::Value,
}

/// A model file as its nodes and triangles.
#[derive(Default)]
pub struct Model {
    pub nodes: Vec<Node>,
    pub prims: Vec<Prim>,
}

impl Model {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let gltf = eo_assets::material_extensions::parse_glb(bytes).map_err(|e| anyhow::anyhow!("glTF parse: {e}"))?;
        let (doc, blob) = (&gltf.document, gltf.blob.as_deref());
        let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("no scene")?;
        let mut out = Self::default();
        let mut stack: Vec<_> = scene.nodes().map(|n| (n, None, Mat4::IDENTITY)).collect();
        while let Some((node, parent, above)) = stack.pop() {
            let world = above * Mat4::from_cols_array_2d(&node.transform().matrix());
            let at = out.nodes.len();
            out.nodes.push(Node {
                name: node.name().unwrap_or("").to_owned(),
                parent,
                world,
                extras: node.extras().as_ref().and_then(|e| serde_json::from_str(e.get()).ok()).unwrap_or_default(),
            });
            stack.extend(node.children().map(|c| (c, Some(at), world)));
            for p in node.mesh().into_iter().flat_map(|m| m.primitives()) {
                let reader = p.reader(|b| match b.source() {
                    gltf::buffer::Source::Bin => blob,
                    gltf::buffer::Source::Uri(_) => None,
                });
                let Some(positions) = reader.read_positions() else { continue };
                let positions: Vec<Vec3> = positions.map(|v| world.transform_point3(Vec3::from(v))).collect();
                let indices = reader.read_indices().map_or_else(|| (0..positions.len() as u32).collect(), |i| i.into_u32().collect());
                let material = p.material().name().unwrap_or("").to_owned();
                out.prims.push(Prim { node: at, role: blender_slot(&material).0.to_owned(), material, positions, indices });
            }
        }
        Ok(out)
    }

    fn node(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.name == name)
    }

    /// Whether `node` is `top` or under it.
    fn under(&self, mut node: usize, top: usize) -> bool {
        loop {
            if node == top {
                return true;
            }
            match self.nodes[node].parent {
                Some(p) => node = p,
                None => return false,
            }
        }
    }

    fn pivot(&self, node: usize) -> Vec3 {
        self.nodes[node].world.transform_point3(Vec3::ZERO)
    }

    /// The bounds of the node's geometry and its children's.
    fn bounds(&self, top: usize) -> Option<(Vec3, Vec3)> {
        bounds(self.prims.iter().filter(|p| self.under(p.node, top)).flat_map(|p| p.positions.iter().copied()))
    }

    /// The first thing straight over `from`, metres.
    fn overhead(&self, from: Vec3) -> Option<f32> {
        let mut near: Option<f32> = None;
        for p in &self.prims {
            for t in p.indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|i| p.positions[t[i] as usize]);
                // in plan first: most triangles are nowhere near
                if a.x.max(b.x).max(c.x) < from.x || a.x.min(b.x).min(c.x) > from.x || a.z.max(b.z).max(c.z) < from.z || a.z.min(b.z).min(c.z) > from.z {
                    continue;
                }
                let (ab, ac) = (b - a, c - a);
                let det = ab.x * ac.z - ac.x * ab.z;
                if det.abs() < 1e-9 {
                    continue;
                }
                let (dx, dz) = (from.x - a.x, from.z - a.z);
                let (u, v) = ((dx * ac.z - ac.x * dz) / det, (ab.x * dz - dx * ab.z) / det);
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                    let up = a.y + u * ab.y + v * ac.y - from.y;
                    if up > 0.0 && near.is_none_or(|n| up < n) {
                        near = Some(up);
                    }
                }
            }
        }
        near
    }
}

fn bounds(points: impl Iterator<Item = Vec3>) -> Option<(Vec3, Vec3)> {
    points.fold(None, |b, p| Some(b.map_or((p, p), |(lo, hi): (Vec3, Vec3)| (lo.min(p), hi.max(p)))))
}

fn mid((lo, hi): (Vec3, Vec3)) -> Vec3 {
    (lo + hi) * 0.5
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
    Middle,
}

impl Side {
    fn of(x: f32, middle: f32) -> Self {
        if x > middle { Self::Left } else if x < -middle { Self::Right } else { Self::Middle }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Wheel {
    pub center: Vec3,
    /// Unit, away from the driver.
    pub axis: Vec3,
    /// To the middle of the rim's tube.
    pub radius: f32,
}

impl Wheel {
    /// The point of the rim at `hour` of the clock face the driver reads.
    pub fn at_hour(&self, hour: f32) -> Vec3 {
        let up = (Vec3::Y - self.axis * self.axis.y).normalize_or(Vec3::Y);
        let left = up.cross(self.axis);
        let turn = hour * std::f32::consts::TAU / 12.0;
        self.center + (up * turn.cos() - left * turn.sin()) * self.radius
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirrorSlot {
    Inside,
    Left,
    Right,
}

#[derive(Clone, Copy, Debug)]
pub struct Mirror {
    pub center: Vec3,
    /// Half the glass's bounds.
    pub half: Vec3,
}

#[derive(Clone, Debug, Default)]
pub struct Points {
    pub eye: Option<Vec3>,
    /// Keys FL, FR, RL, RR.
    pub seats: BTreeMap<String, Vec3>,
    pub wheel: Option<Wheel>,
    /// Right hand, left hand.
    pub grips: Option<[Vec3; 2]>,
    pub shifter: Option<Vec3>,
    pub throttle: Option<Vec3>,
    pub brake: Option<Vec3>,
    pub clutch: Option<Vec3>,
    pub mirrors: BTreeMap<MirrorSlot, Mirror>,
    /// Keys speed, rpm, fuel, temp: each needle's pivot.
    pub dials: BTreeMap<&'static str, Vec3>,
    /// The centre screen: middle and half size (x, y).
    pub screen: Option<(Vec3, [f32; 2])>,
}

#[derive(Clone, Debug)]
pub struct Opening {
    pub id: String,
    pub kind: OpeningKind,
    pub side: Side,
    /// The node that moves, by name.
    pub node: String,
    pub pivot: Vec3,
    /// Unit axis, and the signed angle fully open (rad). None: the model gives no hinge.
    pub hinge: Option<(Vec3, f32)>,
    /// A sliding door's way from shut to open.
    pub slide: Vec<Vec3>,
    pub handle: Option<Vec3>,
    pub inner_handle: Option<Vec3>,
    pub sill: Option<Vec3>,
    pub window: Option<(Vec3, Vec3)>,
    /// The seat this way in serves.
    pub seat: Option<String>,
    /// The moving parts' box, shut, body space.
    pub bounds: Option<(Vec3, Vec3)>,
}

impl Opening {
    /// The moving parts' transform in body space, `t` from 0 shut to 1 open.
    pub fn transform(&self, t: f32) -> Mat4 {
        let t = t.clamp(0.0, 1.0);
        if let Some(last) = self.slide.len().checked_sub(1) {
            let along = t * last as f32;
            let i = (along as usize).min(last.saturating_sub(1));
            let to = self.slide[(i + 1).min(last)];
            return Mat4::from_translation(self.slide[i].lerp(to, along - i as f32));
        }
        let Some((axis, angle)) = self.hinge else { return Mat4::IDENTITY };
        Mat4::from_translation(self.pivot) * Mat4::from_quat(Quat::from_axis_angle(axis, angle * t)) * Mat4::from_translation(-self.pivot)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LampRole {
    Head,
    Daytime,
    Tail,
    Brake,
    HighStop,
    Reverse,
    Indicator,
    Plate,
}

#[derive(Clone, Copy, Debug)]
pub struct Lamp {
    pub role: LampRole,
    pub side: Side,
    /// Front half of the car.
    pub front: bool,
    pub center: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Keeps the car out of play.
    Missing,
    Gap,
}

#[derive(Clone, Debug)]
pub struct Problem {
    pub level: Level,
    pub text: String,
}

pub struct Rig {
    pub profile: Arc<Profile>,
    pub points: Points,
    pub openings: BTreeMap<String, Opening>,
    pub lamps: Vec<Lamp>,
    /// The roles the model's materials name.
    pub roles: BTreeSet<String>,
    pub size: (Vec3, Vec3),
    pub problems: Vec<Problem>,
}

/// The node names that open, and the opening's id.
const OPENINGS: [(&str, &str); 14] = [
    ("Door_FL", "FL"), ("Door_FR", "FR"), ("Door_RL", "RL"), ("Door_RR", "RR"), ("Door_RearL", "RearL"), ("Door_RearR", "RearR"),
    ("Door_Slide", "Slide"), ("Door_F1", "F1"), ("Door_F2", "F2"), ("Door_R1", "R1"), ("Door_R2", "R2"), ("Trunk", "Trunk"),
    ("Hood", "Bonnet"), ("Tailgate", "Trunk"),
];

fn vec3(v: &serde_json::Value) -> Option<Vec3> {
    let a = v.as_array()?;
    Some(Vec3::new(a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32, a.get(2)?.as_f64()? as f32))
}

/// The hinge a node's extras give, in either spelling the files use.
fn hinge(extras: &serde_json::Value, world: Mat4) -> Option<(Vec3, f32)> {
    let get = |camel: &str, snake: &str| extras.get(camel).or_else(|| extras.get(snake));
    let axis = world.transform_vector3(vec3(get("hingeAxis", "hinge_axis")?)?).normalize_or_zero();
    let angle = (get("openSign", "open_sign")?.as_f64()? * get("openLimitRadians", "open_limit_radians")?.as_f64()?) as f32;
    (axis != Vec3::ZERO && angle != 0.0 && angle.is_finite()).then_some((axis, angle))
}

fn openings(model: &Model, profile: &Profile, seats: &BTreeMap<String, Vec3>) -> BTreeMap<String, Opening> {
    let mut out = BTreeMap::new();
    for (name, id) in OPENINGS {
        let Some(node) = model.node(name) else { continue };
        let n = &model.nodes[node];
        let mut hinged = hinge(&n.extras, n.world);
        let mut id = id;
        // a van's second rear door is filed under the catalogue's "Trunk"
        if id == "Trunk" && hinged.is_some_and(|(a, _)| a.y.abs() > 0.7) {
            id = "RearR";
        }
        let spec = profile.openings.get(id).cloned().unwrap_or_default();
        let slide: Vec<Vec3> = spec.slide_m.map(|s| vec![Vec3::ZERO, Vec3::from(s)]).or_else(|| {
            n.extras.get("slidePath").and_then(|p| p.as_array()).map(|p| p.iter().filter_map(vec3).collect())
        }).unwrap_or_default();
        let kind = spec.kind.unwrap_or(match id {
            "Trunk" => OpeningKind::Trunk,
            "Bonnet" => OpeningKind::Bonnet,
            _ if !slide.is_empty() => OpeningKind::Slide,
            _ => OpeningKind::Door,
        });
        let (axis, angle) = (spec.axis.map(Vec3::from), spec.angle_deg.map(f32::to_radians));
        if axis.is_some() || angle.is_some() {
            let base = hinged.unwrap_or((Vec3::Y, 1.1));
            let angle = angle.map_or(base.1, |a| a.abs() * base.1.signum());
            hinged = Some((axis.unwrap_or(base.0).normalize_or(base.0), angle));
        }
        let pivot = model.pivot(node);
        let shape = model.bounds(node);
        let centre = shape.map_or(pivot, mid);
        let under = |prefixes: &[&str]| {
            bounds(model.prims.iter().filter(|p| {
                model.under(p.node, node) && prefixes.iter().any(|x| model.nodes[p.node].name.starts_with(x))
            }).flat_map(|p| p.positions.iter().copied()))
        };
        let handle = spec.handle.map(Vec3::from).or_else(|| {
            let named = |x: &str| model.nodes.iter().position(|c| c.name == format!("{x}_{id}"));
            let at = named("Handle").or_else(|| named("HandleCup"))?;
            Some(model.bounds(at).map_or_else(|| model.pivot(at), mid))
        });
        let seat = spec.seat.clone().or_else(|| seats.contains_key(id).then(|| id.to_owned()));
        out.insert(id.to_owned(), Opening {
            bounds: shape,
            id: id.to_owned(),
            kind,
            side: Side::of(centre.x, 0.2),
            node: name.to_owned(),
            pivot,
            hinge: hinged,
            slide,
            handle,
            inner_handle: spec.inner_handle.map(Vec3::from),
            sill: spec.sill.map(Vec3::from).or_else(|| shape.map(|(lo, _)| Vec3::new(centre.x, lo.y, centre.z))),
            window: under(&["Glass_", "Window_"]),
            seat,
        });
    }
    out
}

fn lamps(model: &Model) -> Vec<Lamp> {
    let mut found: BTreeMap<(LampRole, u8, bool), Vec<Vec3>> = BTreeMap::new();
    for p in &model.prims {
        let name = model.nodes[p.node].name.as_str();
        let role = match p.role.as_str() {
            _ if name.contains("PlateLamp") => LampRole::Plate,
            "VehicleHeadlamp" => LampRole::Head,
            "VehicleDRL" => LampRole::Daytime,
            "VehicleTaillamp" | "VehicleBrakeLamp" if name.contains("HighStop") => LampRole::HighStop,
            "VehicleTaillamp" => LampRole::Tail,
            "VehicleBrakeLamp" => LampRole::Brake,
            "VehicleReverse" => LampRole::Reverse,
            "VehicleIndicator" => LampRole::Indicator,
            _ => continue,
        };
        // the two sides of one lamp part are one primitive: split at the middle
        for side in [Side::Left, Side::Right, Side::Middle] {
            let half: Vec<Vec3> = p.positions.iter().copied().filter(|v| Side::of(v.x, 0.15) == side).collect();
            if let Some(b) = bounds(half.iter().copied()) {
                found.entry((role, side as u8, mid(b).z > 0.0)).or_default().extend([b.0, b.1]);
            }
        }
    }
    found.into_iter().filter_map(|((role, side, front), points)| {
        let side = [Side::Left, Side::Right, Side::Middle][usize::from(side)];
        Some(Lamp { role, side, front, center: mid(bounds(points.into_iter())?) })
    }).collect()
}

fn wheel(model: &Model) -> (Option<Wheel>, Vec<Vec3>) {
    let top = model.node("SteeringWheel_Rim").or_else(|| model.node("SteeringWheel_Hub")).or_else(|| model.node("SteeringWheel"));
    let rim: Vec<Vec3> = top.map(|t| model.prims.iter().filter(|p| model.under(p.node, t)).flat_map(|p| p.positions.iter().copied()).collect()).unwrap_or_default();
    let found = (|| {
        let axis = crate::cockpit::plane_normal(&rim)?;
        let center = mid(bounds(rim.iter().copied())?);
        let flat = |p: Vec3| {
            let d = p - center;
            (d - axis * d.dot(axis)).length()
        };
        // the outermost vertices are the rim's outer face; its tube is about 36 mm across
        let outer = rim.iter().map(|&p| flat(p)).fold(0.0_f32, f32::max);
        (outer > 0.12).then_some(Wheel { center, axis, radius: outer - 0.018 })
    })();
    (found, rim)
}

fn points(model: &Model, profile: &Profile) -> (Points, Vec<Vec3>) {
    let given = &profile.points;
    let mut out = Points::default();
    for seat in ["FL", "FR", "RL", "RR"] {
        if let Some(n) = model.node(&format!("Seat_{seat}")) {
            out.seats.insert(seat.to_owned(), model.pivot(n));
        }
    }
    // a rear bench without seat nodes: the two places, 0.35 m behind its front edge (estimate)
    if let (Some(fl), Some((lo, hi))) = (out.seats.get("FL").copied(), model.node("RearBench").and_then(|n| model.bounds(n))) {
        for (seat, x) in [("RL", fl.x.abs()), ("RR", -fl.x.abs())] {
            out.seats.entry(seat.to_owned()).or_insert(Vec3::new(x, fl.y, (hi.z - 0.35).max(lo.z)));
        }
    }
    out.seats.extend(given.seats.iter().map(|(k, v)| (k.clone(), Vec3::from(*v))));
    out.eye = given.eye.map(Vec3::from).or_else(|| {
        let seat = out.seats.get("FL")?;
        let back = if seat.y > UPRIGHT_SEAT_M { UPRIGHT_BACK_M } else { EYE_BACK_M };
        Some(*seat + Vec3::new(0.0, EYE_UP_M, -back))
    });
    let (found, rim) = wheel(model);
    out.wheel = found;
    let [right, left] = given.grip_clock.unwrap_or([3.0 - GRIP_HIGH_HOURS, 9.0 + GRIP_HIGH_HOURS]);
    out.grips = found.map(|w| [w.at_hour(right), w.at_hour(left)]);
    out.shifter = given.shifter.map(Vec3::from).or_else(|| {
        let n = model.nodes.iter().position(|n| ["Selector", "ShiftLever", "Shifter", "GearLever"].iter().any(|s| n.name.contains(s)))?;
        model.bounds(n).map(mid)
    });
    // the pedals' pads, told apart by where they hang: clutch, brake, throttle from the left
    let mut pads: Vec<Vec<Vec3>> = Vec::new();
    if let Some(n) = model.node("Pedals") {
        let mut all: Vec<Vec3> = model.prims.iter().filter(|p| model.under(p.node, n)).flat_map(|p| p.positions.iter().copied()).collect();
        all.sort_by(|a, b| b.x.total_cmp(&a.x));
        for v in all {
            match pads.last_mut() {
                Some(pad) if pad.last().is_some_and(|l| l.x - v.x < 0.025) => pad.push(v),
                _ => pads.push(vec![v]),
            }
        }
    }
    let pads: Vec<Vec3> = pads.into_iter().filter_map(|p| bounds(p.into_iter()).map(mid)).collect();
    let (clutch, brake, throttle) = match pads[..] {
        [b, t] => (None, Some(b), Some(t)),
        [c, b, t] => (Some(c), Some(b), Some(t)),
        _ => (None, None, None),
    };
    let set = given.pedals.unwrap_or_default();
    out.throttle = set.throttle.map(Vec3::from).or(throttle);
    out.brake = set.brake.map(Vec3::from).or(brake);
    out.clutch = set.clutch.map(Vec3::from).or(clutch);
    // the mirrors' glass, by where it is; a pair of glasses in one primitive is split
    let mut glass: BTreeMap<MirrorSlot, Vec<Vec3>> = BTreeMap::new();
    for p in model.prims.iter().filter(|p| p.role == "VehicleMirror") {
        for &v in &p.positions {
            let slot = match Side::of(v.x, 0.3) {
                Side::Middle => MirrorSlot::Inside,
                Side::Left => MirrorSlot::Left,
                Side::Right => MirrorSlot::Right,
            };
            glass.entry(slot).or_default().push(v);
        }
    }
    out.mirrors = glass.into_iter().filter_map(|(slot, v)| {
        let (lo, hi) = bounds(v.into_iter())?;
        Some((slot, Mirror { center: mid((lo, hi)), half: (hi - lo) * 0.5 }))
    }).collect();
    for (key, node) in [("speed", "Needle_Speedometer"), ("rpm", "Needle_RPM"), ("fuel", "Needle_Fuel"), ("temp", "Needle_Temperature")] {
        if let Some(n) = model.node(node) {
            out.dials.insert(key, model.pivot(n));
        }
    }
    // a screen farther than 0.22 m from the middle is the driver's cluster (cockpit.rs)
    let screen = bounds(model.prims.iter().filter(|p| p.role == "VehicleScreen").flat_map(|p| p.positions.iter().copied()).filter(|v| v.x <= 0.22));
    out.screen = given.screen.map(|s| (Vec3::from(s.center), s.half)).or_else(|| screen.map(|(lo, hi)| (mid((lo, hi)), [(hi.x - lo.x) * 0.5, (hi.y - lo.y) * 0.5])));
    (out, rim)
}

fn check(model: &Model, rig: &Rig, rim: &[Vec3]) -> Vec<Problem> {
    let (p, points) = (&rig.profile, &rig.points);
    let mut out = Vec::new();
    let mut say = |level: Level, text: String| out.push(Problem { level, text });
    use Level::{Gap, Missing};
    if p.abilities.interior {
        if !points.seats.contains_key("FL") {
            say(Missing, "no interior: no driver's seat (node Seat_FL)".into());
        }
        if points.wheel.is_none() {
            say(Missing, "no interior: no steering wheel (node SteeringWheel_Rim)".into());
        }
    } else {
        say(Missing, "no interior (profile)".into());
    }
    match points.eye.map(|eye| (eye, model.overhead(eye))) {
        Some((eye, None)) => say(Missing, format!("eye point above the roof: nothing over ({:.2}, {:.2}, {:.2})", eye.x, eye.y, eye.z)),
        Some((_, Some(up))) if up < HEADROOM_M => say(Missing, format!("eye point inside the roof: {:.0} mm under it", up * 1000.0)),
        Some(_) => {}
        None => say(Missing, "no eye point".into()),
    }
    if let Some(grips) = points.grips {
        for (hand, g) in ["right", "left"].into_iter().zip(grips) {
            let off = rim.iter().map(|v| v.distance(g)).fold(f32::MAX, f32::min);
            if off > GRIP_REACH_M {
                say(Missing, format!("grip off the rim: the {hand} hand is {:.0} mm from it", off * 1000.0));
            }
        }
    }
    let doors: &[&str] = match p.kind {
        Kind::Sedan | Kind::Wagon | Kind::Suv | Kind::Pickup | Kind::Patrol => &["FL", "FR", "RL", "RR"],
        Kind::Van => &["FL", "FR"],
        Kind::Bus => &["F1", "R1"],
    };
    let driver = if p.kind == Kind::Bus { "F1" } else { "FL" };
    for id in doors {
        if !rig.openings.contains_key(*id) {
            let level = if *id == driver { Missing } else { Gap };
            let what = match *id { "RL" | "RR" => "no rear door", _ => "no door" };
            say(level, format!("{what} {id} (node Door_{id})"));
        }
    }
    if p.kind == Kind::Van {
        if !rig.openings.contains_key("Slide") {
            say(Gap, "no sliding door (node Door_Slide)".into());
        }
        if !rig.openings.contains_key("RearL") || !rig.openings.contains_key("RearR") {
            say(Gap, "no pair of rear doors (nodes Door_RearL and Trunk or Door_RearR)".into());
        }
    } else if p.kind != Kind::Bus && !rig.openings.contains_key("Trunk") {
        say(Gap, "no trunk or tailgate (node Trunk)".into());
    }
    if p.kind != Kind::Bus && !rig.openings.contains_key("Bonnet") {
        say(Gap, "no bonnet (node Hood)".into());
    }
    for o in rig.openings.values() {
        if o.hinge.is_none() && o.slide.len() < 2 {
            let level = if o.id == driver { Missing } else { Gap };
            say(level, format!("no hinge on {} (node {} has no hingeAxis, openSign, openLimitRadians)", o.id, o.node));
        }
        if o.handle.is_none() && matches!(o.kind, OpeningKind::Door | OpeningKind::Slide) && p.kind != Kind::Bus {
            say(Gap, format!("no handle on {} (node Handle_{})", o.id, o.id));
        }
    }
    let empty_bay = model.nodes.iter().all(|n| !n.name.starts_with("EngineBay"));
    if rig.openings.contains_key("Bonnet") && empty_bay {
        say(Gap, "nothing under the bonnet (no EngineBay node)".into());
    }
    for (slot, name) in [(MirrorSlot::Inside, "inside"), (MirrorSlot::Left, "left"), (MirrorSlot::Right, "right")] {
        if !points.mirrors.contains_key(&slot) && !(slot == MirrorSlot::Inside && p.kind == Kind::Van) {
            say(Gap, format!("no {name} mirror glass (a VehicleMirror material)"));
        }
    }
    if p.abilities.seats > 2 && p.kind != Kind::Bus && !points.seats.contains_key("RL") {
        say(Gap, "no rear seats (nodes Seat_RL and Seat_RR or RearBench, or points.seats)".into());
    }
    for slot in [MirrorSlot::Left, MirrorSlot::Right] {
        if points.mirrors.get(&slot).is_some_and(|m| m.half.x < 0.02) {
            say(Gap, format!("the {} mirror's glass is edge-on: it has no width for the driver to look into", if slot == MirrorSlot::Left { "left" } else { "right" }));
        }
    }
    for (missing, what) in [
        (!points.dials.contains_key("speed"), "no speedometer needle (node Needle_Speedometer)"),
        (!points.dials.contains_key("rpm"), "no engine-speed needle (node Needle_RPM)"),
        (points.screen.is_none(), "no centre screen (a VehicleScreen material)"),
        (points.throttle.is_none() || points.brake.is_none(), "no pedals to put feet on (node Pedals, or points.pedals)"),
        (points.shifter.is_none(), "no shifter (a node named Selector or ShiftLever, or points.shifter)"),
    ] {
        if missing {
            say(Gap, what.into());
        }
    }
    let has = |role| rig.lamps.iter().any(|l| l.role == role);
    for (roles, level, what) in [
        (&[LampRole::Head][..], Missing, "headlamp (VehicleHeadlamp)"),
        (&[LampRole::Tail], Missing, "tail lamp (VehicleTaillamp)"),
        (&[LampRole::Brake, LampRole::HighStop, LampRole::Tail], Missing, "brake lamp (VehicleBrakeLamp)"),
        (&[LampRole::Indicator], Gap, "indicator (VehicleIndicator)"),
        (&[LampRole::Reverse], Gap, "reverse lamp (VehicleReverse)"),
    ] {
        if !roles.iter().any(|r| has(*r)) {
            say(level, format!("no lamp role: {what}"));
        }
    }
    let unknown: BTreeSet<&str> = model.prims.iter().filter(|p| !crate::automotive::known_material(&p.material)).map(|p| p.material.as_str()).collect();
    for name in unknown {
        say(Gap, format!("unknown material {name:?}: the game guesses its role"));
    }
    out
}

impl Rig {
    pub fn build(model: &Model, profile: Arc<Profile>) -> Self {
        let (points, rim) = points(model, &profile);
        let mut rig = Rig {
            openings: openings(model, &profile, &points.seats),
            lamps: lamps(model),
            roles: model.prims.iter().map(|p| p.role.clone()).collect(),
            size: bounds(model.prims.iter().flat_map(|p| p.positions.iter().copied())).unwrap_or_default(),
            problems: Vec::new(),
            points,
            profile,
        };
        rig.problems = check(model, &rig, &rim);
        rig
    }

    /// Nothing that keeps it out of play.
    pub fn passes(&self) -> bool {
        self.problems.iter().all(|p| p.level != Level::Missing)
    }

    /// The check's report in plain words.
    pub fn report(&self) -> String {
        let p = &self.profile;
        let (lo, hi) = self.size;
        let at = |v: Option<Vec3>| v.map_or("-".to_owned(), |v| format!("({:.3}, {:.3}, {:.3})", v.x, v.y, v.z));
        let mut out = format!("{} ({:?}), drawn {:.2} x {:.2} x {:.2} m\n", p.body, p.kind, hi.z - lo.z, hi.x - lo.x, hi.y - lo.y);
        out += &format!("{}\n", if self.passes() { "PASSES: may be entered" } else { "FAILS: stays out of play" });
        for level in [Level::Missing, Level::Gap] {
            for problem in self.problems.iter().filter(|x| x.level == level) {
                out += &format!("  {}: {}\n", if level == Level::Missing { "MISSING" } else { "gap" }, problem.text);
            }
        }
        out += &format!("eye {}  shifter {}  throttle {}  brake {}\n", at(self.points.eye), at(self.points.shifter), at(self.points.throttle), at(self.points.brake));
        out += &format!("seats: {}\n", self.points.seats.iter().map(|(k, v)| format!("{k} {}", at(Some(*v)))).collect::<Vec<_>>().join("  "));
        if let (Some(w), Some(g)) = (self.points.wheel, self.points.grips) {
            out += &format!("wheel {} axis {} radius {:.3}; hands {} {}\n", at(Some(w.center)), at(Some(w.axis)), w.radius, at(Some(g[0])), at(Some(g[1])));
        }
        for (slot, m) in &self.points.mirrors {
            out += &format!("mirror {slot:?} {} half {}\n", at(Some(m.center)), at(Some(m.half)));
        }
        if let Some((c, h)) = self.points.screen {
            out += &format!("screen {} half {:.3} x {:.3}\n", at(Some(c)), h[0], h[1]);
        }
        for o in self.openings.values() {
            let way = match o.hinge {
                Some((axis, angle)) => format!("hinge {} axis {} {:.0} deg", at(Some(o.pivot)), at(Some(axis)), angle.to_degrees()),
                None if o.slide.len() > 1 => format!("slides {}", at(o.slide.last().copied())),
                None => "no hinge".to_owned(),
            };
            out += &format!("opening {:6} {:?} {:?} {way}; handle {}\n", o.id, o.kind, o.side, at(o.handle));
        }
        let mut lamps: BTreeMap<LampRole, u32> = BTreeMap::new();
        self.lamps.iter().for_each(|l| *lamps.entry(l.role).or_default() += 1);
        out + &format!("lamps: {lamps:?}\n")
    }
}

/// The rig of the file `bytes` under `body`'s profile.
pub fn read(body: &str, bytes: &[u8]) -> Result<Rig> {
    let profile = eo_data::vehicle_profile::get(body).with_context(|| format!("{body} has no profile ({}/{body}.json)", eo_data::vehicle_profile::DIR))?;
    Ok(Rig::build(&Model::read(bytes)?, profile))
}

/// The running game's `body`: its finest file under its profile, kept until either changes.
/// None: no profile, or its model cannot be read (said once).
pub fn of(lib: &Library, body: &str) -> Option<Arc<Rig>> {
    type Kept = BTreeMap<String, (String, u64, Option<Arc<Rig>>)>;
    static KEPT: Mutex<Kept> = Mutex::new(BTreeMap::new());
    let lod = lib.meta.vehicle_lods.get(body)?.first()?;
    let revision = eo_data::vehicle_profile::revision();
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((sha, at, rig)) = kept.get(body)
        && *sha == lod.sha256
        && *at == revision
    {
        return rig.clone();
    }
    let profile = eo_data::vehicle_profile::get(body);
    let rig = profile.and_then(|profile| {
        let root = eo_data::DataPaths::discover().ok()?.repo_root;
        crate::catalog::read_verified(&root, &lod.asset())
            .and_then(|bytes| Model::read(&bytes))
            .map(|model| Arc::new(Rig::build(&model, profile)))
            .inspect_err(|e| eprintln!("vehicle {body}: {e:#}"))
            .ok()
    });
    kept.insert(body.to_owned(), (lod.sha256.clone(), revision, rig.clone()));
    rig
}

static CHECKED: AtomicBool = AtomicBool::new(false);

/// (`--vehicle-check`) Whether a car that fails the check is kept out of play.
pub fn set_check(on: bool) {
    CHECKED.store(on, Ordering::Relaxed);
}

/// Whether the player may get into `body` by its profile and its model: with `--vehicle-check`
/// a car that fails the check stays out of play. A car with no profile is as it was before.
pub fn may_enter(lib: &Library, body: &str) -> bool {
    match eo_data::vehicle_profile::get(body).filter(|_| CHECKED.load(Ordering::Relaxed)) {
        None => true,
        Some(p) => p.abilities.enter && of(lib, body).is_none_or(|r| r.passes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::AgentsJs;

    fn rig(body: &str) -> Rig {
        let mut js = AgentsJs::load_fleet(true).unwrap();
        js.apply_studio_cars().unwrap();
        js.apply_fleet_v5().unwrap();
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        read(body, &crate::catalog::read_verified(&root, &js.vehicles[body].lods[0].asset()).unwrap()).unwrap()
    }

    #[test]
    fn the_sedan_reads_from_its_nodes_and_passes() {
        let r = rig("sedan");
        assert!(r.passes(), "{}", r.report());
        assert_eq!(r.points.seats["FL"], Vec3::new(0.37, 0.49, -0.1));
        // the driver's view as eo-app drive_eye.rs places it
        assert!((r.points.eye.unwrap() - Vec3::new(0.308, 1.125, -0.22)).length() < 1e-4);
        let w = r.points.wheel.unwrap();
        assert!((w.center - Vec3::new(0.37, 0.84, 0.4)).length() < 0.02 && (0.16..0.2).contains(&w.radius) && w.axis.z > 0.8, "{w:?}");
        let [right, left] = r.points.grips.unwrap();
        assert!(right.x < w.center.x && left.x > w.center.x, "{right} {left}");
        assert!(r.points.throttle.unwrap().x < r.points.brake.unwrap().x, "the throttle is the right foot's");
        for id in ["FL", "FR", "RL", "RR", "Trunk", "Bonnet"] {
            assert!(r.openings[id].hinge.is_some(), "{id}");
        }
        assert_eq!(r.openings["FL"].side, Side::Left);
        // fully open, the driver's door's free edge is farther out than its hinge
        let tail = Vec3::new(0.87, 0.8, -0.1);
        assert!(r.openings["FL"].transform(1.0).transform_point3(tail).x > 1.4);
        assert!(r.points.mirrors.len() == 3 && r.points.dials.len() == 4 && r.points.screen.is_some());
    }

    #[test]
    fn a_roof_through_the_eye_is_found() {
        let flat = |y: f32| Model {
            nodes: vec![Node { name: "Roof".into(), parent: None, world: Mat4::IDENTITY, extras: serde_json::Value::Null }],
            prims: vec![Prim {
                node: 0,
                role: "VehiclePaint".into(),
                material: "VehiclePaint".into(),
                positions: vec![Vec3::new(-1.0, y, -1.0), Vec3::new(1.0, y, -1.0), Vec3::new(0.0, y, 1.0)],
                indices: vec![0, 1, 2],
            }],
        };
        let eye = Vec3::new(0.37, 1.125, -0.22);
        assert!((flat(1.145).overhead(eye).unwrap() - 0.02).abs() < 1e-5);
        assert_eq!(flat(1.0).overhead(eye), None, "a roof under the eye is not over it");
        let mut profile = (*eo_data::vehicle_profile::get("sedan").unwrap()).clone();
        profile.points.eye = Some(eye.to_array());
        assert!(Rig::build(&flat(1.145), Arc::new(profile)).report().contains("eye point inside the roof"));
    }

    #[test]
    fn a_hole_in_the_model_is_said_in_words_and_keeps_the_car_out() {
        // the sedan's own profile names an eye; the hole is a car whose profile names none
        let mut profile = (*eo_data::vehicle_profile::get("sedan").unwrap()).clone();
        profile.points.eye = None;
        let empty = Rig::build(&Model::default(), Arc::new(profile));
        assert!(!empty.passes());
        let said = empty.report();
        for word in ["no interior", "no rear door RL", "no door FL", "no lamp role: headlamp", "no eye point"] {
            assert!(said.contains(word), "{word}: {said}");
        }
    }
}
