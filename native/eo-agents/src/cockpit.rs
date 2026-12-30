//! The parts the driver looks at that move: the steering wheel and the speed and engine needles
//! of any body that names them (`SteeringWheel_Rim` / `SteeringWheel_Hub`, `Needle_Speedometer`,
//! `Needle_RPM`). The cook marks their vertices and measures their pivots and axes; the renderer
//! puts a table of them after the joint rows, and `agents_common.wgsl` turns them from the
//! car's own instance: steer, speed and the engine's speed. The same table holds where each body's
//! two screens are, so their pictures (agents_draw.wgsl `ag_cockpit_screen`) sit on the glass.

use crate::library::Library;
use glam::{Mat3, Vec3};

/// Vertex parts (`AgentVertex::tag` bits 16..24), free between the workshop's 25 and the
/// local coupe's 32. agents_common.wgsl reads the same numbers.
pub const PART_STEERING_WHEEL: u32 = 27;
pub const PART_NEEDLE_SPEED: u32 = 28;
pub const PART_NEEDLE_RPM: u32 = 29;
pub const PART_NEEDLE_FUEL: u32 = 30;
pub const PART_NEEDLE_TEMP: u32 = 31;

/// The dials' full scales: the project's record (eo-player vehicle/instruments.rs `fractions`,
/// 120 mph and 8000 rpm).
pub const SPEED_FULL_MPS: f32 = 120.0 * 0.44704;
pub const RPM_FULL: f32 = 8000.0;

/// The car instance's `clip` bits that carry the engine's speed as a share of [`RPM_FULL`]
/// (bits 16..24 are the wear's, 24..32 the bus livery's).
pub const CLIP_RPM_MASK: u32 = 0xfff;

/// Eight rows a model: wheel hub, wheel axis, speed pivot, speed axis, rpm pivot, rpm axis,
/// cluster screen, centre screen. A zero axis: the body has no such part. A screen row is its
/// middle (x, y) and half size (x, y) in the body's own metres; a zero size: no such screen.
pub type Rows = [[f32; 4]; 8];

/// A screen farther than this from the middle is the driver's cluster, else the centre one:
/// every body's centre screen ends at 0.22 m or less, its cluster screen lies past it (the files).
const CLUSTER_X_M: f32 = 0.22;

/// The table's mark in its last row, so a shader reads it only when it is there.
pub const MAGIC: f32 = 27041.0;

pub fn part_of(node: &str) -> Option<u32> {
    match node {
        "SteeringWheel_Rim" | "SteeringWheel_Hub" => Some(PART_STEERING_WHEEL),
        "Needle_Speedometer" => Some(PART_NEEDLE_SPEED),
        "Needle_RPM" => Some(PART_NEEDLE_RPM),
        "Needle_Fuel" => Some(PART_NEEDLE_FUEL),
        "Needle_Temperature" => Some(PART_NEEDLE_TEMP),
        _ => None,
    }
}

pub fn clip_with_rpm(clip: u32, rpm: f64) -> u32 {
    let share = (rpm as f32 / RPM_FULL).clamp(0.0, 1.0);
    (clip & !CLIP_RPM_MASK) | (share * CLIP_RPM_MASK as f32).round() as u32
}

/// What the cook gathers from a body's nodes and turns into its [`Rows`].
#[derive(Clone, Debug, Default)]
pub struct Rig {
    pub wheel: Vec<Vec3>,
    /// Every needle's node origin, the still ones too: they lie on the dials' face.
    pub dials: Vec<Vec3>,
    pub speed: Option<Vec3>,
    pub rpm: Option<Vec3>,
    /// The cluster screen's and the centre screen's bounds.
    pub screens: [Option<(Vec3, Vec3)>; 2],
    /// Each needle's node origin and corners: speed, engine, fuel, temperature ([`needle_of`]).
    pub needles: [(Option<Vec3>, Vec<Vec3>); 4],
    /// Corners of parts that print a dial face of the file's own (white marks, a texture).
    pub print: Vec<Vec3>,
}

pub fn needle_of(node: &str) -> Option<usize> {
    ["Needle_Speedometer", "Needle_RPM", "Needle_Fuel", "Needle_Temperature"].iter().position(|n| *n == node)
}

/// Whether a file's part carries a printed face: a print material or a picture. White marks cut
/// out of mesh are none: unlit, and worn to slivers by the file's own reduction, they make way for
/// the drawn face ([`add_dial_faces`]).
pub fn prints(source: &str, textured: bool) -> bool {
    textured || source.contains("print")
}

/// The direction the points spread least in, turned to +z (away from the driver): a ring's or a
/// flat face's normal. None when the points span no plane.
pub fn plane_normal(points: &[Vec3]) -> Option<Vec3> {
    if points.len() < 3 {
        return None;
    }
    let mean = points.iter().copied().sum::<Vec3>() / points.len() as f32;
    let mut c = Mat3::ZERO;
    for &p in points {
        let d = p - mean;
        c = c + Mat3::from_cols(d * d.x, d * d.y, d * d.z);
    }
    let trace = c.x_axis.x + c.y_axis.y + c.z_axis.z;
    // the largest direction of (trace - c) is the smallest of c
    let flipped = Mat3::from_diagonal(Vec3::splat(trace)) - c;
    let mut n = Vec3::new(0.0, -0.3, 0.95).normalize();
    for _ in 0..200 {
        n = (flipped * n).normalize_or_zero();
    }
    // points on one line leave the normal free
    let across = points.iter().map(|&p| (p - mean).cross(n).length_squared()).sum::<f32>();
    let spread = points.iter().map(|&p| (p - mean).length_squared()).sum::<f32>();
    if n == Vec3::ZERO || spread <= 0.0 || across <= 0.0 {
        return None;
    }
    Some(if n.z < 0.0 { -n } else { n })
}

impl Rig {
    /// A vertex of a screen's glass.
    pub fn screen(&mut self, at: Vec3) {
        let which = usize::from(at.x <= CLUSTER_X_M);
        let (lo, hi) = self.screens[which].get_or_insert((at, at));
        (*lo, *hi) = (lo.min(at), hi.max(at));
    }

    /// The faces to draw, one a needle, on a body whose file prints none. Empty without a
    /// speedometer, or where a print stands round it.
    pub fn faces(&self) -> Vec<Face> {
        let Some(rows) = self.rows() else { return vec![] };
        let axis = [rows[3], rows[5]].into_iter().map(|r| Vec3::from_slice(&r)).find(|a| a.length_squared() > 0.5);
        let Some(axis) = axis.map(Vec3::normalize) else { return vec![] };
        // right and up as the driver reads the face (the body's left is +x)
        let right = (Vec3::NEG_X + axis * axis.x).normalize();
        let up = right.cross(axis);
        let across = |v: Vec3| v - axis * v.dot(axis);
        let mut faces = vec![];
        for (kind, (pivot, corners)) in self.needles.iter().enumerate() {
            let Some(pivot) = *pivot else { continue };
            let Some(tip) = corners.iter().map(|&v| across(v - pivot)).max_by(|a, b| a.length().total_cmp(&b.length())) else { continue };
            let length = tip.length();
            if length < 0.005 {
                continue;
            }
            // a print on any dial: the file has its own faces
            let printed = self.print.iter().any(|&v| across(v - pivot).length() < length * PRINT_REACH && (v - pivot).dot(axis).abs() < 0.03);
            if printed {
                return vec![];
            }
            // half a millimetre in front of the blade's back (1.1 mm thick in the files): over the
            // face the file has there (the sport sedan's stands 0.6 mm before the blade's back),
            // under the needle's front
            let depth = corners.iter().filter(|&&v| across(v - pivot).length() > 0.5 * length).map(|&v| (v - pivot).dot(axis)).fold(f32::MIN, f32::max);
            faces.push(Face {
                kind,
                centre: pivot + axis * (depth - 0.0005),
                axis,
                right,
                up,
                // inside the bezel: the files' inner rings start 1.12 to 1.17 needle lengths out
                radius: length * if kind < 2 { 1.1 } else { 1.35 },
                rest: tip.dot(up).atan2(tip.dot(right)),
            });
        }
        if faces.iter().any(|f| f.kind == 0) { faces } else { vec![] }
    }

    pub fn rows(&self) -> Option<Rows> {
        let mut rows = [[0.0; 4]; 8];
        if !self.wheel.is_empty() {
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for &p in &self.wheel {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            if let Some(axis) = plane_normal(&self.wheel) {
                rows[0] = ((lo + hi) * 0.5).extend(0.0).to_array();
                rows[1] = axis.extend(0.0).to_array();
            }
        }
        // the dial face's normal from the needle pivots; two dials alone leave it free, and a
        // cluster then leans some 15 degrees back to the eye (measured on the sedan and wagon)
        let face = plane_normal(&self.dials).filter(|n| n.z > 0.8).unwrap_or(Vec3::new(0.0, -0.26, 0.966));
        for (row, pivot) in [(2, self.speed), (4, self.rpm)] {
            if let Some(at) = pivot {
                rows[row] = at.extend(0.0).to_array();
                rows[row + 1] = face.extend(0.0).to_array();
            }
        }
        for (row, screen) in (6..).zip(self.screens) {
            if let Some((lo, hi)) = screen {
                let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
                rows[row] = [mid.x, mid.y, half.x.max(1e-3), half.y.max(1e-3)];
            }
        }
        (rows != [[0.0; 4]; 8]).then_some(rows)
    }
}

/// A print this many needle lengths from a pivot is the dial's own (the wagon's marks reach 1.4).
const PRINT_REACH: f32 = 1.3;

/// Corners round a drawn face.
const FACE_SIDES: u32 = 40;

/// The surface kind (`surface_code`'s bits 7..11) a drawn dial face carries; agents_draw.wgsl
/// reads the same number. Its slot is none, so no finish is ever bound over it.
pub const DIAL_KIND: u32 = 13;

const FACE_NAME: &str = "DialFace";

/// A dial face to draw (agents_draw.wgsl `ag_dial_face`).
#[derive(Clone, Copy, Debug)]
pub struct Face {
    /// 0 speed, 1 engine, 2 fuel, 3 temperature.
    pub kind: usize,
    pub centre: Vec3,
    pub axis: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub radius: f32,
    /// The needle's angle in the file, from `right` towards `up` (radians): its zero.
    pub rest: f32,
}

/// Where a fuel or temperature needle stands when empty or cold: lower left, as its face prints
/// it (agents_draw.wgsl `ag_dial_face`), from the face's `right` towards `up`.
const EMPTY_ANGLE: f32 = -2.35619;

/// Parks a body's fuel and temperature needles at empty and cold, so that the shader turns them
/// by the reading alone (car_screen.wgsl `ag_nav_needle`).
fn park_fluid_needles(vertices: &mut [crate::AgentVertex], faces: &[Face]) {
    for f in faces.iter().filter(|f| f.kind >= 2) {
        let part = PART_NEEDLE_FUEL + f.kind as u32 - 2;
        let turn = glam::Quat::from_axis_angle(f.axis, f.rest - EMPTY_ANGLE);
        for v in vertices.iter_mut().filter(|v| (v.tag >> 16) & 255 == part) {
            v.pos = (f.centre + turn * (Vec3::from(v.pos) - f.centre)).to_array();
        }
    }
}

/// A needle's material, drawn by `DIAL_KIND` as kind 4: lit all over, so that the needles are
/// the brightest part of the cluster.
const NEEDLE_KIND: f32 = 4.0;

/// How much of its colour the satin ring round a dial keeps: a real cluster's surround is dark,
/// its numerals and needles bright.
const RING_SHARE: f32 = 0.2;

/// Gives the needles the lit material and darkens the rings round the drawn faces.
fn quiet_the_rings(body: &mut crate::vehicles::CookedBody, faces: &[Face], dash: usize) {
    let is_needle = |part: u32| needle_part(part).is_some();
    let needle = {
        let mut m = body.materials[dash];
        crate::automotive::Bindings::default().bind("VehicleInterior", &mut m);
        m.base = [NEEDLE_KIND / 4.0, 0.0, 0.0, 1.0];
        m.rough_flatten = (DIAL_KIND << 7) as f32;
        m.layer = -1;
        m.emissive = [0.0; 4];
        push_material(body, m)
    };
    for v in &mut body.vertices {
        if is_needle((v.tag >> 16) & 255) {
            v.tag = (v.tag & !0xffff) | needle;
        }
    }
    let rings = crate::automotive::cabin_parts::whole_trim(body, |v| {
        let material = (v.tag & 0xffff) as usize;
        body.material_names.get(material).is_some_and(|n| n.starts_with("VehicleTrimSatin"))
            && faces.iter().any(|f| (Vec3::from(v.pos) - f.centre).length() < f.radius * 1.45)
    });
    let mut darker = std::collections::BTreeMap::new();
    for i in rings {
        let v = body.vertices[i];
        let material = (v.tag & 0xffff) as usize;
        let dark = *darker.entry(material).or_insert_with(|| {
            let mut m = body.materials[material];
            m.base = [m.base[0] * RING_SHARE, m.base[1] * RING_SHARE, m.base[2] * RING_SHARE, m.base[3]];
            push_material(body, m)
        });
        body.vertices[i].tag = (v.tag & !0xffff) | dark;
    }
}

/// Takes away the marks a file cuts out of mesh on the dials that now have a drawn face.
fn drop_the_marks(body: &mut crate::vehicles::CookedBody, faces: &[Face]) {
    let mark = |v: &crate::AgentVertex| {
        let at = Vec3::from(v.pos);
        body.material_names.get((v.tag & 0xffff) as usize).is_some_and(|n| n.starts_with("VehicleLivery"))
            && needle_part((v.tag >> 16) & 255).is_none()
            && faces.iter().any(|f| (at - f.centre).dot(f.axis).abs() < 0.03 && (at - f.centre).length() < f.radius * 1.45)
    };
    let gone: Vec<bool> = body.vertices.iter().map(mark).collect();
    // (the corners' runs keep their counts: a triangle of one corner draws nothing)
    for t in body.opaque.chunks_exact_mut(3).filter(|t| t.iter().all(|&i| gone[i as usize])) {
        t[1] = t[0];
        t[2] = t[0];
    }
}

fn needle_part(part: u32) -> Option<u32> {
    [PART_NEEDLE_SPEED, PART_NEEDLE_RPM, PART_NEEDLE_FUEL, PART_NEEDLE_TEMP].contains(&part).then_some(part)
}

/// How far past the place its profile gives a screen's glass may stand (m), and how deep it leans.
const SCREEN_SLACK_M: f32 = 0.004;
const SCREEN_DEEP_M: f32 = 0.035;

/// A body whose file has no screen material, by the place its profile gives (`points.screen`): the
/// gloss panel there becomes the centre screen.
pub fn light_the_screen(body: &mut crate::vehicles::CookedBody, id: &str) {
    let given = eo_data::vehicle_profile::get(id).and_then(|p| p.points.screen);
    let Some(given) = given.filter(|_| body.cockpit.screens[1].is_none()) else { return };
    let Some(dash) = body.material_names.iter().position(|n| n == "VehicleInterior" || n.starts_with("VehicleInterior@")) else { return };
    let (middle, half) = (Vec3::from(given.center), given.half);
    let glass: Vec<usize> = (0..body.vertices.len())
        .filter(|&i| {
            let v = &body.vertices[i];
            let off = (Vec3::from(v.pos) - middle).abs();
            off.x <= half[0] + SCREEN_SLACK_M && off.y <= half[1] + SCREEN_SLACK_M && off.z <= SCREEN_DEEP_M
                && body.material_names.get((v.tag & 0xffff) as usize).is_some_and(|n| n.starts_with("VehicleTrimGloss"))
        })
        .collect();
    if glass.is_empty() {
        return;
    }
    // the cabin's own lighting, the screen's finish by its name, and the black of a screen that is off
    let mut m = body.materials[dash];
    m.base = [0.002, 0.002, 0.003, 1.0];
    let material = push_named(body, m, "VehicleScreen");
    for i in glass {
        let v = &mut body.vertices[i];
        v.tag = (v.tag & !0xffff) | material;
        let at = Vec3::from(v.pos);
        body.cockpit.screen(at);
    }
}

/// A material of the cook's own, under a name of no slot (the library binds finishes by name).
fn push_material(body: &mut crate::vehicles::CookedBody, m: crate::AgentMaterial) -> u32 {
    push_named(body, m, FACE_NAME)
}

fn push_named(body: &mut crate::vehicles::CookedBody, m: crate::AgentMaterial, name: &str) -> u32 {
    let material = body.materials.len() as u32;
    body.materials.push(m);
    body.material_names.push(name.to_owned());
    body.extensions.resize(body.materials.len(), Default::default());
    if !body.extension_maps.is_empty() {
        body.extension_maps.resize_with(body.materials.len(), Default::default);
    }
    material
}

/// What the fuel and temperature gauges read: litres in the tank and the coolant's heat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fluids {
    pub fuel_l: f32,
    pub coolant_c: f32,
}

/// The numbers a car's fluids follow, from its driving record and its kind.
#[derive(Clone, Copy, Debug)]
pub struct FluidSpec {
    pub tank_l: f32,
    pub power_kw: f32,
    pub mass_kg: f32,
}

/// Coolant at the thermostat, and as a car stands overnight in the city.
const RUNNING_C: f32 = 90.0;
const COLD_C: f32 = 16.0;

impl FluidSpec {
    pub fn of(body: &str) -> FluidSpec {
        use eo_data::vehicle_profile::Kind;
        let profile = eo_data::vehicle_profile::get(body);
        let record = profile.as_ref().map(|p| p.driving.record.clone()).unwrap_or_default();
        // (read once: `drive_hud` asks every frame)
        static TABLE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        let table = TABLE.get_or_init(|| serde_json::from_str(include_str!("../../eo-player/data/vehicles.json")).unwrap_or_default());
        let of = |name: &str, own: f64| param_of(table, &record, name).or_else(|| param_of(table, "vehicle/sedan", name)).unwrap_or(own) as f32;
        // (a profile has no tank field yet: the usual size of its kind)
        let tank_l = match profile.as_ref().map(|p| &p.kind) {
            Some(Kind::Van | Kind::Pickup) => 95.0,
            Some(Kind::Suv) => 70.0,
            Some(Kind::Bus) => 450.0,
            _ => 62.0,
        };
        FluidSpec { tank_l, power_kw: of("power_hp", 175.0) * 0.7457, mass_kg: of("curb_lb", 3500.0) * 0.45359 }
    }

    /// A car as first taken: most of a tank, cold.
    pub fn parked(&self) -> Fluids {
        Fluids { fuel_l: self.tank_l * 0.72, coolant_c: COLD_C }
    }

    /// `dt` seconds with the engine at `rpm` (0: off), driving at `speed` m/s and gaining
    /// `accel` m/s2. The engine's power is what moves the mass against rolling and the air; it
    /// burns 0.36 l a kWh over its idle, and warms the coolant to the thermostat in minutes.
    pub fn step(&self, f: Fluids, speed: f32, accel: f32, rpm: f32, dt: f32) -> Fluids {
        if rpm <= 0.0 {
            return Fluids { coolant_c: f.coolant_c + (COLD_C - f.coolant_c) * (dt / 3600.0).min(1.0), ..f };
        }
        let v = speed.abs();
        let kw = ((self.mass_kg * (accel.max(0.0) + 0.12) * v + 0.41 * v * v * v) / 1000.0).clamp(0.0, self.power_kw);
        let idle_lph = 0.5 + self.power_kw * 0.004;
        let fuel_l = (f.fuel_l - (idle_lph + 0.36 * kw) / 3600.0 * dt).max(0.0);
        let warm = 1.0 / 150.0 + kw / 8000.0;
        let coolant_c = f.coolant_c + (RUNNING_C - f.coolant_c) * (1.0 - (-warm * dt).exp());
        Fluids { fuel_l, coolant_c }
    }
}

/// The gauges' shares: fuel of the tank, coolant from 40 to 140 degrees (90 is the middle).
pub fn gauge_shares(f: Fluids, spec: &FluidSpec) -> [f32; 2] {
    [(f.fuel_l / spec.tank_l).clamp(0.0, 1.0), ((f.coolant_c - 40.0) / 100.0).clamp(0.0, 1.0)]
}

/// The running game's fluids of the car `car` (`body`), moved on to `now` seconds: each car
/// keeps its own while the game runs (parked cars are not saved between runs).
pub fn fluids_of(car: usize, body: &str, speed: f32, rpm: f32, now: f64) -> [f32; 2] {
    type Kept = std::collections::BTreeMap<usize, (Fluids, f64, f32)>;
    static KEPT: std::sync::Mutex<Kept> = std::sync::Mutex::new(Kept::new());
    let spec = FluidSpec::of(body);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let (f, at, v) = kept.get(&car).copied().unwrap_or((spec.parked(), now, speed));
    let dt = (now - at).clamp(0.0, 1.0) as f32;
    // too short a step tells nothing of the acceleration
    if dt < 0.05 && kept.contains_key(&car) {
        return gauge_shares(f, &spec);
    }
    let accel = if dt > 0.0 { (speed.abs() - v.abs()) / dt } else { 0.0 };
    let next = spec.step(f, speed, accel, rpm, dt);
    kept.insert(car, (next, now, speed));
    gauge_shares(next, &spec)
}

/// A record's number, its own or that of the record it `uses`.
fn param_of(table: &serde_json::Value, id: &str, name: &str) -> Option<f64> {
    let mut id = id.to_owned();
    for _ in 0..8 {
        let r = table["records"].as_array()?.iter().find(|r| r["id"] == id.as_str())?;
        if let Some(v) = r["params"][name]["value"].as_f64() {
            return Some(v);
        }
        id = r["uses"].as_str()?.to_owned();
    }
    None
}

/// The dial and HUD use the engine the player drives. Cache the result until
/// the driving table or the profile changes.
pub fn redline_rpm(body: &str) -> f32 {
    type Kept = ((u64, u64), std::collections::BTreeMap<String, f32>);
    static KEPT: std::sync::Mutex<Kept> = std::sync::Mutex::new(((0, 0), std::collections::BTreeMap::new()));
    // (a switch is a value of the table: setting one counts it up too)
    let now = (eo_player::vehicle::settings::revision(), eo_data::vehicle_profile::revision());
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if kept.0 != now {
        *kept = (now, Default::default());
    }
    if let Some(&red) = kept.1.get(body) {
        return red;
    }
    let red = driven_redline(body);
    kept.1.insert(body.to_owned(), red);
    red
}

fn driven_redline(body: &str) -> f32 {
    use eo_player::vehicle::settings;
    if let Ok(spec) = eo_player::vehicle::profiled::player_spec(body) {
        return spec.rated_rpm() as f32;
    }
    // A body nobody can drive has only its record.
    let record = eo_data::vehicle_profile::get(body).map(|p| p.driving.record.clone()).filter(|r| !r.is_empty()).unwrap_or_else(|| {
        let mut record = String::from("vehicle/");
        for c in body.chars() {
            if c.is_ascii_uppercase() {
                record.push('_');
            }
            record.push(c.to_ascii_lowercase());
        }
        record
    });
    // the records as they are now, live edits and all
    let records = settings::records();
    let rated = |id: &str| records.get(id).and_then(|r| r.params.get("rated_rpm")).and_then(|p| p.number().ok());
    rated(&record).or_else(|| rated("vehicle/sedan")).unwrap_or(6000.0) as f32
}

/// Puts a disc behind every needle of a body whose file prints no faces, each with a material of
/// its own that says which dial it is (`base`: kind / 4, the needle's zero in turns, the red
/// line's share of [`RPM_FULL`]), for the shader to print. `uv` runs 0..1 across and up it.
pub fn add_dial_faces(body: &mut crate::vehicles::CookedBody, id: &str, fine_normals: bool) {
    let faces = body.cockpit.faces();
    body.cockpit.print = Vec::new();
    // the file's own dash material, to be lit as it is
    let dash = body.material_names.iter().position(|n| n == "VehicleInterior" || n.starts_with("VehicleInterior@"));
    let Some(dash) = dash else { return };
    park_fluid_needles(&mut body.vertices, &faces);
    if !faces.is_empty() {
        quiet_the_rings(body, &faces, dash);
        drop_the_marks(body, &faces);
    }
    for face in faces {
        let mut m = body.materials[dash];
        // the dash's finish for its master and flags; no slot after, so none is bound over it
        crate::automotive::Bindings::default().bind("VehicleInterior", &mut m);
        let turns = (face.rest / std::f32::consts::TAU).rem_euclid(1.0);
        m.base = [face.kind as f32 / 4.0, turns, redline_rpm(id) / RPM_FULL, 1.0];
        m.rough_flatten = (DIAL_KIND << 7) as f32;
        m.layer = -1;
        m.emissive = [0.0; 4];
        let material = push_material(body, m);
        let n = -face.axis;
        let normal = if fine_normals { crate::vehicles::pack_normal_fine(n) } else { crate::vehicles::pack_normal(n) };
        let base = body.vertices.len() as u32;
        let rim = (0..FACE_SIDES).map(|k| {
            let (sin, cos) = (k as f32 / FACE_SIDES as f32 * std::f32::consts::TAU).sin_cos();
            (cos, sin)
        });
        for (x, y) in std::iter::once((0.0, 0.0)).chain(rim) {
            let pos = face.centre + (face.right * x + face.up * y) * face.radius;
            let uv = [x, y].map(|v| ((v * 0.5 + 0.5) * 65535.0).round() as u16);
            body.vertices.push(crate::AgentVertex { pos: pos.to_array(), normal, uv, joints: [0; 4], weights: [0; 4], tag: material });
        }
        let start = body.opaque.len() as u32;
        for k in 0..FACE_SIDES {
            body.opaque.extend([base, base + 1 + k, base + 1 + (k + 1) % FACE_SIDES]);
        }
        body.triangles += FACE_SIDES;
        if let Some(runs) = &mut body.corner_runs {
            runs.extend((0..FACE_SIDES).map(|k| crate::vehicles::CornerRun { glass: false, start: start + 3 * k, count: 3, corner: 0 }));
        }
    }
}

/// The joint rows as the GPU gets them: `lib.bones`, then eight rows a model, then one row with the
/// table's first row, the model count and [`MAGIC`].
pub fn bones_with_table(lib: &Library) -> Vec<[f32; 4]> {
    let mut out = lib.bones.clone();
    let cockpits = &lib.meta.vehicle_cockpits;
    if cockpits.is_empty() {
        return out;
    }
    let first = out.len();
    for model in 0..lib.models.len() as u32 {
        out.extend(cockpits.get(&model).copied().unwrap_or([[0.0; 4]; 8]));
    }
    out.push([first as f32, lib.models.len() as f32, MAGIC, 0.0]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(tilt: f32) -> Vec<Vec3> {
        let lean = glam::Quat::from_rotation_x(-tilt);
        (0..48)
            .map(|i| {
                let a = i as f32 / 48.0 * std::f32::consts::TAU;
                Vec3::new(0.37, 0.84, 0.4) + lean * Vec3::new(0.185 * a.cos(), 0.185 * a.sin(), 0.0)
            })
            .collect()
    }

    #[test]
    fn a_tilted_wheel_gives_its_hub_and_axis() {
        let rows = Rig { wheel: ring(0.45), ..Default::default() }.rows().unwrap();
        assert!((Vec3::from_slice(&rows[0]) - Vec3::new(0.37, 0.84, 0.4)).length() < 1e-3);
        let want = glam::Quat::from_rotation_x(-0.45) * Vec3::Z;
        assert!(Vec3::from_slice(&rows[1]).dot(want) > 0.999);
        assert_eq!(rows[3], [0.0; 4], "no needle");
    }

    #[test]
    fn needles_turn_about_the_dial_face() {
        let dials = vec![Vec3::new(0.317, 0.859, 0.691), Vec3::new(0.438, 0.859, 0.691), Vec3::new(0.523, 0.837, 0.685), Vec3::new(0.232, 0.837, 0.685)];
        let rows = Rig { speed: Some(dials[0]), dials, ..Default::default() }.rows().unwrap();
        let axis = Vec3::from_slice(&rows[3]);
        assert!(axis.z > 0.9 && axis.x.abs() < 0.02, "{axis}");
    }

    #[test]
    fn a_screen_past_the_middle_is_the_cluster() {
        let mut rig = Rig::default();
        for x in [0.33, 0.59, 0.02, 0.22] {
            rig.screen(Vec3::new(x, 1.3, 1.1));
            rig.screen(Vec3::new(x, 1.38, 1.14));
        }
        let rows = rig.rows().unwrap();
        assert!((rows[6][0] - 0.46).abs() < 1e-4 && (rows[6][2] - 0.13).abs() < 1e-4, "{:?}", rows[6]);
        assert!((rows[7][0] - 0.12).abs() < 1e-4 && (rows[7][3] - 0.04).abs() < 1e-4, "{:?}", rows[7]);
    }

    /// A speed and an engine needle resting at -138 degrees on a face leaning as the sedan's.
    fn cluster() -> Rig {
        let mut rig = Rig::default();
        for (i, x) in [(0, 0.317_f32), (1, 0.438)] {
            let pivot = Vec3::new(x, 0.859, 0.691);
            let (sin, cos) = (-138.0_f32).to_radians().sin_cos();
            // the body's left is +x, so the driver's right is -x
            let tip = pivot + Vec3::new(-cos, sin, 0.0) * 0.041;
            rig.needles[i] = (Some(pivot), vec![pivot, tip]);
            rig.dials.push(pivot);
        }
        rig.speed = Some(Vec3::new(0.317, 0.859, 0.691));
        rig.rpm = Some(Vec3::new(0.438, 0.859, 0.691));
        rig
    }

    #[test]
    fn the_needle_points_at_its_tick() {
        let rig = cluster();
        let faces = rig.faces();
        assert_eq!(faces.len(), 2);
        let sweep = 4.60767_f32;
        // the needle's sweep and the shader's, one number
        assert!(include_str!("../../eo-render/src/agents_common.wgsl").contains("4.60767"));
        assert!(include_str!("../../eo-render/src/agents_draw.wgsl").contains("const AG_DIAL_SWEEP: f32 = 4.60767;"));
        // and the needles' speed and engine scales are the dials' own
        let common = include_str!("../../eo-render/src/agents_common.wgsl");
        assert!(common.contains(&format!("abs(a.speed) / {SPEED_FULL_MPS}")), "{SPEED_FULL_MPS}");
        assert!(common.contains("f32(a.clip & 0xfffu) / 4095.0 * 4.60767"));
        let rows = rig.rows().unwrap();
        for f in &faces {
            let (pivot, corners) = &rig.needles[f.kind];
            let (pivot, tip) = (pivot.unwrap(), corners[1]);
            let axis = Vec3::from_slice(&rows[3 + 2 * f.kind]);
            // 0, 60 mph and the red line, as shares of the dial; each is a tick of its own dial
            // (the speed dial's numerals are every 20 mph; its ticks every 5)
            let speeds: Vec<(f32, f32)> = [0.0, 5.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0].iter().map(|mph| (mph / 120.0, 24.0)).collect();
            let shares: &[(f32, f32)] = if f.kind == 0 { &speeds } else { &[(0.0, 16.0), (6000.0 / 8000.0, 16.0), (5500.0 / 8000.0, 16.0)] };
            for &(share, ticks) in shares {
                assert!(((share * ticks).round() - share * ticks).abs() < 1e-4, "no tick at {share}");
                let turned = glam::Quat::from_axis_angle(axis, share * sweep) * (tip - pivot);
                let needle = turned.dot(f.up).atan2(turned.dot(f.right));
                let tick = f.rest - share * sweep;
                let off = (needle - tick).sin().atan2((needle - tick).cos()).to_degrees();
                assert!(off.abs() < 0.5, "dial {} at {share}: {off} degrees", f.kind);
            }
        }
    }

    #[test]
    fn a_body_that_prints_its_own_face_is_left_alone() {
        let mut rig = cluster();
        rig.print.push(Vec3::new(0.317, 0.899, 0.695));
        assert!(rig.faces().is_empty());
        assert!(prints("VehicleInterior", true) && prints("VehicleInterior | instrument print", false));
        assert!(!prints("VehicleTrimSatin", false) && !prints("VehicleInterior:7", false));
        assert!(!prints("VehicleLiveryWhite", false), "marks cut out of mesh make way for the drawn face");
    }

    fn rated_of(table: &serde_json::Value, id: &str) -> Option<f64> {
        param_of(table, id, "rated_rpm")
    }

    #[test]
    fn each_body_has_its_records_red_line() {
        // the profile's record, not the body's name: the van drives on `vehicle/van`
        let table: serde_json::Value = serde_json::from_str(include_str!("../../eo-player/data/vehicles.json")).unwrap();
        use eo_player::vehicle::{profiled::player_spec, settings};
        let original = settings::own_drive();
        for own in [false, true] {
            settings::set_own_drive(own);
            let mut moved = vec![];
            for (body, profile) in eo_data::vehicle_profile::all().iter() {
                let red = redline_rpm(body);
                let record = &profile.driving.record;
                let base = rated_of(&table, record);
                if let Ok(spec) = player_spec(body) {
                    assert_eq!(red, spec.rated_rpm() as f32, "{body}");
                } else if let Some(rated) = base {
                    assert_eq!(red, rated as f32, "{body} by {record}");
                }
                if base.is_some_and(|rpm| red != rpm as f32) {
                    moved.push((body.clone(), red));
                }
            }
            assert_eq!([redline_rpm("sedan"), redline_rpm("patrolSedan"), redline_rpm("sedanSport")], [6000.0, 5500.0, 5550.0]);
            // With shared engines the luxury sedan uses the standard sedan's
            // engine. Normal play gives each its own engine.
            let mut expected = vec![("deliveryVan".to_owned(), 3800.0)];
            if !own {
                expected.push(("sedanLuxe".to_owned(), 6000.0));
            }
            assert_eq!(moved, expected);
        }
        settings::set_own_drive(original);
    }

    #[test]
    fn the_gauges_follow_the_engine_and_the_needle_parks_at_empty() {
        let spec = FluidSpec::of("sedan");
        assert!(spec.power_kw > 100.0 && spec.mass_kg > 1200.0, "{spec:?}");
        let mut f = spec.parked();
        for _ in 0..240 {
            f = spec.step(f, 0.0, 0.0, 800.0, 1.0);
        }
        assert!(f.coolant_c > 70.0 && f.coolant_c < 90.1, "warm after four idle minutes: {f:?}");
        let idle = spec.parked().fuel_l - f.fuel_l;
        assert!(idle > 0.05 && idle < 0.15, "litres idled: {idle}");
        let road = spec.step(spec.parked(), 30.0, 0.0, 2500.0, 240.0);
        assert!(spec.parked().fuel_l - road.fuel_l > 3.0 * idle);
        assert_eq!(spec.step(f, 0.0, 0.0, 0.0, 1.0).fuel_l, f.fuel_l, "no engine, no fuel");
        let face = Face { kind: 2, centre: Vec3::ZERO, axis: Vec3::Z, right: Vec3::NEG_X, up: Vec3::Y, radius: 0.02, rest: std::f32::consts::FRAC_PI_2 };
        let mut v = [crate::AgentVertex { pos: [0.0, 0.01, 0.0], normal: [0; 4], uv: [0; 2], joints: [0; 4], weights: [0; 4], tag: PART_NEEDLE_FUEL << 16 }];
        park_fluid_needles(&mut v, &[face]);
        let at = Vec3::from(v[0].pos);
        assert!((at.dot(face.up).atan2(at.dot(face.right)) - EMPTY_ANGLE).abs() < 1e-3, "{at}");
    }

    #[test]
    fn needles_are_lit_and_the_rings_round_the_dials_darkened() {
        let mut body = crate::vehicles::CookedBody::default();
        let mut satin = crate::AgentMaterial::default();
        satin.base = [0.56, 0.565, 0.575, 1.0];
        body.materials = vec![crate::AgentMaterial::default(), satin];
        body.material_names = vec!["VehicleInterior".into(), "VehicleTrimSatin".into()];
        let at = |pos: [f32; 3], tag: u32| crate::AgentVertex { pos, normal: [0; 4], uv: [0; 2], joints: [0; 4], weights: [0; 4], tag };
        // a needle, the ring round the face, satin trim elsewhere in the cabin
        body.vertices = vec![at([0.0, 0.01, 0.0], PART_NEEDLE_SPEED << 16), at([0.028, 0.0, 0.0], 1), at([0.5, 0.0, 0.0], 1)];
        let face = Face { kind: 0, centre: Vec3::ZERO, axis: Vec3::Z, right: Vec3::NEG_X, up: Vec3::Y, radius: 0.025, rest: 0.0 };
        quiet_the_rings(&mut body, &[face], 0);
        let of = |v: &crate::AgentVertex| body.materials[(v.tag & 0xffff) as usize];
        assert_eq!(of(&body.vertices[0]).base[0], NEEDLE_KIND / 4.0);
        assert_eq!(body.vertices[0].tag >> 16, PART_NEEDLE_SPEED, "the needle keeps its part");
        assert!((of(&body.vertices[1]).base[0] - 0.56 * RING_SHARE).abs() < 1e-5);
        assert_eq!(body.vertices[2].tag, 1, "trim away from the dials as it was");
    }

    #[test]
    fn only_a_whole_piece_of_satin_trim_is_a_dial_ring() {
        let mut body = crate::vehicles::CookedBody::default();
        let mut satin = crate::AgentMaterial::default();
        satin.base = [0.56, 0.565, 0.575, 1.0];
        body.materials = vec![crate::AgentMaterial::default(), satin];
        body.material_names = vec!["VehicleInterior".into(), "VehicleTrimSatin".into()];
        // A separate ring and a long strip that runs past it. Only the last
        // corner of the strip is outside the search radius.
        body.vertices = [
            [0.02, 0., 0.], [0.02, 0.01, 0.], [0.025, 0., 0.],
            [-0.03, 0., 0.], [-0.03, 0.005, 0.], [-0.035, 0., 0.], [-0.12, 0.005, 0.],
        ].map(|pos| crate::AgentVertex { pos, tag: 1, ..Default::default() }).to_vec();
        body.opaque = vec![0, 1, 2, 3, 4, 5, 4, 6, 5];
        let face = Face { kind: 0, centre: Vec3::ZERO, axis: Vec3::Z, right: Vec3::NEG_X, up: Vec3::Y, radius: 0.025, rest: 0.0 };
        quiet_the_rings(&mut body, &[face], 0);
        for v in &body.vertices[..3] {
            assert_eq!(body.materials[v.tag as usize].base[0], 0.56 * RING_SHARE);
        }
        assert!(body.vertices[3..].iter().all(|v| v.tag == 1));
    }

    #[test]
    fn the_shader_knows_the_mirrors_slot() {
        // agents_draw.wgsl AG_SLOT_MIRROR is this place plus one
        assert_eq!(crate::automotive::SLOTS[19].0, "VehicleMirror");
    }

    #[test]
    fn the_engine_speed_keeps_the_other_bits() {
        let c = clip_with_rpm(0xabcd_0000, 4000.0);
        assert_eq!(c & !CLIP_RPM_MASK, 0xabcd_0000);
        assert!((c & CLIP_RPM_MASK) as i64 - 2048 < 2);
        assert_eq!(clip_with_rpm(0, 20000.0), CLIP_RPM_MASK);
    }

    #[test]
    fn the_table_sits_after_the_bones_and_says_so() {
        let mut lib = Library { bones: vec![[1.0; 4]; 3], models: vec![Default::default(); 2], ..Default::default() };
        assert_eq!(bones_with_table(&lib).len(), 3, "no cockpit, no table");
        lib.meta.vehicle_cockpits.insert(1, [[2.0; 4]; 8]);
        let out = bones_with_table(&lib);
        assert_eq!(out.len(), 3 + 16 + 1);
        assert_eq!(out[19], [3.0, 2.0, MAGIC, 0.0]);
        assert_eq!(out[11], [2.0; 4]);
    }
}
