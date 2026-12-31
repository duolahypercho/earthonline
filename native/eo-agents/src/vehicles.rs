//! The JS game's authored traffic bodies (`HERO_VEHICLE_MANIFEST`), cooked for
//! the agent renderer.
//!
//! Each LOD GLB is verified (byte length + SHA-256, as `loadHeroSedanSource`
//! does) and flattened: every mesh primitive reachable from the default scene
//! with its node transform, POSITION and NORMAL, one index list for the opaque
//! materials and one for the alpha-blended ones (glass and lenses). Every
//! vertex carries its material and its wheel part, read from the rig the JS
//! animates (`instantiateHeroSedan`): the steer pivots `Wheel_FL/FR/RL/RR` at
//! the wheel centres, their `Wheel_XX_Spin` children spinning about the
//! pivot's x axis, and the calipers that steer but do not spin. The bodies
//! carry no textures (checked: no images in any fleet GLB).
//!
//! Materials keep their glTF factors (as the overlay's materials do), with
//! these roles taken by name from the JS overlay:
//! `VehiclePaint` takes the instance paint (`instanceColor` on the paint batch);
//! the lamp materials (`LAMP_CHANNEL_BY_MATERIAL`: VehicleHeadlamp and
//! VehicleDRL head, VehicleTaillamp tail, VehicleBrakeLamp brake, VehicleReverse
//! reverse, VehicleIndicator indicator) emit their `HERO_LAMP` channel colour at
//! the channel's day/night intensity for the lamp state (the authored emissive
//! is replaced, as `heroLampState` drives the lens); a body without its own
//! brake material lights the tail lamps for the brake (`max(tail, brake)`).

use crate::{AgentMaterial, AgentVertex, F_BLEND, F_GLASS, M_BRAKE, M_DRL, M_HEAD, M_INDICATOR, M_PAINT, M_REVERSE, M_TAIL, PART_DRIVER_DOOR, hex_linear, tag};
use anyhow::{Result, anyhow, bail};
use glam::{Mat3, Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Selects the continuous diffuser in agents_draw for a lamp with guide UVs.
pub const LAMP_GUIDE_LAYER: i32 = -3;
/// Workshop paint with a metallic-roughness map in the shared glTF atlas.
pub(crate) const WORKSHOP_PAINT: i32 = -6;
/// Silvered optical surface, distinct from decorative chrome in the ray pass.
pub(crate) const WORKSHOP_MIRROR: i32 = -7;

/// Cabin seat, steering wheel, and door-hinge metadata extracted per vehicle body
/// (stored in `Library::meta.vehicle_cabins` for NPC car entry/exit and seated drivers).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct VehicleCabinMeta {
    /// Driver seat hip/cushion anchor in body space (from GLB `Seat_FL`, else synthesized).
    pub driver_seat: [f32; 3],
    /// Front passenger seat anchor in body space (from GLB `Seat_FR` if present).
    pub passenger_seat: Option<[f32; 3]>,
    /// Steering wheel rim center in body space (from `SteeringWheel_*` centroid, else synthesized).
    pub steering_wheel: [f32; 3],
    /// Driver door hinge pivot (xyz) and signed max open angle radians (w).
    pub driver_door_pivot: [f32; 4],
    /// Driver door unit hinge axis in body space.
    pub driver_door_axis: [f32; 3],
    /// Front passenger door hinge pivot (xyz) and signed max open angle radians (w).
    pub passenger_door_pivot: [f32; 4],
    /// Front passenger door unit hinge axis in body space.
    pub passenger_door_axis: [f32; 3],
    /// Standing station outside the driver door (body space) for `ApproachCar`/`EnterCar`/`ExitCar`.
    pub door_stand_offset: [f32; 3],
}

/// Source runs in draw order, with the new rest positions of vertices
/// that the cook mounted away from the source mesh. Keep this mapping
/// together so a cage never loses the corrections when its order changes.
#[derive(Clone, Debug, Default)]
pub struct CookedPrimitives {
    runs: Vec<[u32; 4]>,
    pub(crate) mounted: Vec<(usize, [f32; 3])>,
}

impl CookedPrimitives {
    pub(crate) fn push(&mut self, run: [u32; 4]) { self.runs.push(run); }
}

impl std::ops::Deref for CookedPrimitives {
    type Target = [[u32; 4]];
    fn deref(&self) -> &Self::Target { &self.runs }
}

/// One cooked LOD of a body (body frame: +y up, +z nose, ground at y = 0).
#[derive(Clone, Debug, Default)]
pub struct CookedBody {
    pub vertices: Vec<AgentVertex>,
    pub opaque: Vec<u32>,
    pub glass: Vec<u32>,
    /// Material per local index (into `materials`).
    pub materials: Vec<AgentMaterial>,
    /// Wheel pivots FL, FR, RL, RR (None when the rig lacks one).
    pub pivots: [Option<[f32; 3]>; 4],
    pub driver_door: Option<DriverDoor>,
    pub passenger_door: Option<DriverDoor>,
    /// Driver & front-passenger seat anchors from GLB `Seat_FL` / `Seat_FR`.
    pub driver_seat: Option<[f32; 3]>,
    /// How far the seat is drawn forward to the wheel (seat_slide.rs), m; `driver_seat` stays the
    /// file's place.
    pub seat_slide: Vec3,
    /// How far the floor lies under the seated driver's shoes (seat_slide.rs `floor_drop`), m.
    pub floor_drop: f32,
    pub driver_handle: Option<[f32; 3]>,
    pub passenger_seat: Option<[f32; 3]>,
    /// Steering wheel center in body space.
    pub steering_wheel: Option<[f32; 3]>,
    /// The moving steering wheel and needles (cockpit.rs).
    pub cockpit: crate::cockpit::Rig,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub triangles: u32,
    pub material_names: Vec<String>,
    /// Keep factory texture factors on a workshop body at every detail level.
    pub workshop_pigment: bool,
    /// glTF factors in local material order, before the library deduplicates rows.
    pub extensions: Vec<eo_assets::material_extensions::MaterialExtensions>,
    pub extension_maps: Vec<Vec<eo_assets::material_extensions::ExtensionMap>>,
    /// (CM11) Each glTF primitive's run of `vertices`: (node index, primitive index, first
    /// vertex, vertex count), in cook order (automotive::dent_stream maps it to a cage's order).
    pub prims: CookedPrimitives,
    /// (CM8, `--car-wear`) Where each GLB primitive's indices went, in the order they were
    /// cooked: what finds a drawn triangle's corners in the body's baked mask coordinates
    /// (automotive/masks.rs). None when the GLB's corners have no one place (`corner_bases`).
    pub corner_runs: Option<Vec<CornerRun>>,
}

/// (CM8) One GLB primitive's indices in a cooked body: `count` of them from `start` in the
/// glass list (`glass`) or the opaque one, in the primitive's own order; its first corner
/// in the masks' coordinate file is `corner`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CornerRun {
    pub glass: bool,
    pub start: u32,
    pub count: u32,
    pub corner: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct DriverDoor {
    pub axis: [f32; 3],
    pub pivot_and_angle: [f32; 4],
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct Hinge {
    hinge_axis: [f32; 3],
    open_sign: f32,
    open_limit_radians: f32,
}

pub const WHEELS: [&str; 4] = ["Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"];

pub fn pack_normal(n: Vec3) -> [i8; 4] {
    let n = n.normalize_or_zero();
    [(n.x * 127.0).round() as i8, (n.y * 127.0).round() as i8, (n.z * 127.0).round() as i8, 0]
}

/// The steps of a refined component inside one 8-bit step (`pack_normal_fine`).
pub const NORMAL_FINE_STEPS: i32 = 14;

/// (`--car-materials`) `pack_normal`, and in the spare fourth byte what the
/// 8-bit components left: an 8-bit normal is off by up to 0.3 degrees,
/// vertex to vertex at random, which a mirror-like lacquer doubles into
/// ripples in its reflections (a dented-can look at a few metres). The two
/// components smaller than the largest (by the 8-bit values, the lowest
/// axis first on a tie) carry their residual in fourteenths of a step
/// (`c = (e1 + 7) + 15 (e2 + 7)`, 0..224, stored as `c - 112` below 112 and
/// `c - 111` from it: never 0, which stays the people's "no refinement",
/// nor -128); the largest follows from unit length with its 8-bit sign
/// (`unpack_normal_fine`; agents_draw.wgsl `ag_car_normal`). At worst about
/// 0.04 degrees (the 8-bit normal's 0.37). xyz are `pack_normal`'s own, so a
/// reader of xyz alone sees the normal it saw before.
pub fn pack_normal_fine(n: Vec3) -> [i8; 4] {
    let mut q = pack_normal(n);
    let n = n.normalize_or_zero();
    if n == Vec3::ZERO {
        return q;
    }
    let (i, j) = normal_fine_axes([q[0], q[1], q[2]]);
    let e = |k: usize| ((n[k] * 127.0 - q[k] as f32) * NORMAL_FINE_STEPS as f32).round().clamp(-7.0, 7.0) as i32;
    let c = (e(i) + 7) + 15 * (e(j) + 7);
    q[3] = (if c < 112 { c - 112 } else { c - 111 }) as i8;
    q
}

/// The two refined axes of `pack_normal_fine`: all but the largest 8-bit magnitude (the lowest axis wins a tie).
fn normal_fine_axes(q: [i8; 3]) -> (usize, usize) {
    let a = q.map(|c| (c as i32).abs());
    let k = if a[0] >= a[1] && a[0] >= a[2] { 0 } else if a[1] >= a[2] { 1 } else { 2 };
    match k {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

/// The normal `pack_normal_fine` packed, as agents_draw.wgsl `ag_car_normal`
/// reads it (a spare byte of 0: the 8-bit normal, unrefined).
pub fn unpack_normal_fine(p: [i8; 4]) -> Vec3 {
    let q = [p[0], p[1], p[2]];
    if p[3] == 0 {
        return Vec3::new(q[0] as f32, q[1] as f32, q[2] as f32).normalize_or_zero();
    }
    let c = p[3] as i32 + if p[3] < 0 { 112 } else { 111 };
    let (i, j) = normal_fine_axes(q);
    let k = 3 - i - j;
    let mut n = [0f32; 3];
    n[i] = (q[i] as f32 + ((c % 15) - 7) as f32 / NORMAL_FINE_STEPS as f32) / 127.0;
    n[j] = (q[j] as f32 + ((c / 15) - 7) as f32 / NORMAL_FINE_STEPS as f32) / 127.0;
    n[k] = (1.0 - n[i] * n[i] - n[j] * n[j]).max(0.0).sqrt() * if q[k] < 0 { -1.0 } else { 1.0 };
    Vec3::from(n).normalize_or_zero()
}

/// Lamp colours from `HERO_LAMP` (linear).
#[derive(Clone, Debug)]
pub struct LampColours {
    pub head: [f32; 3],
    pub tail: [f32; 3],
    pub brake: [f32; 3],
    pub reverse: [f32; 3],
    pub indicator: [f32; 3],
}

impl LampColours {
    pub fn from_js(js: &crate::catalog::AgentsJs) -> Self {
        let c = |k: &str| js.hero_lamp.get(k).map(|l| hex_linear(&l.hex)).unwrap_or([1.0; 3]);
        Self { head: c("head"), tail: c("tail"), brake: c("brake"), reverse: c("reverse"), indicator: c("indicator") }
    }
}

fn material_of(m: &gltf::Material, lamps: &LampColours) -> AgentMaterial {
    material_named(m, lamps, m.name().unwrap_or(""))
}

/// A light-coloured, unmetallic part of the dials or a needle: the print a cluster lights.
fn dial_lit(node: &str, m: &gltf::Material) -> bool {
    let pbr = m.pbr_metallic_roughness();
    let c = pbr.base_color_factor();
    (node == "Dash_Dials" || node.starts_with("Needle_")) && pbr.metallic_factor() < 0.5 && c[0].max(c[1]).max(c[2]) > 0.3
}

fn material_named(m: &gltf::Material, lamps: &LampColours, name: &str) -> AgentMaterial {
    let pbr = m.pbr_metallic_roughness();
    let bc = pbr.base_color_factor();
    let brushed = eo_assets::glb::is_brushed(name);
    // A finish suffix must not override a reserved lamp, paint or glazing role.
    let name = if brushed { name.split(':').next().unwrap_or(name) } else { name };
    let es = m.emissive_strength().unwrap_or(1.0);
    let e = m.emissive_factor();
    let blend = m.alpha_mode() == gltf::material::AlphaMode::Blend;
    let mut flags = 0u32;
    let mut emissive = [e[0] * es, e[1] * es, e[2] * es, 0.0];
    let mut lamp = |f: u32, c: [f32; 3]| {
        flags |= f;
        emissive = [c[0], c[1], c[2], 0.0];
    };
    match name {
        "VehicleTaillamp" => lamp(M_TAIL, lamps.tail),
        "VehicleBrakeLamp" => lamp(M_BRAKE, lamps.brake),
        "VehicleIndicator" => lamp(M_INDICATOR, lamps.indicator),
        "VehicleHeadlamp" => lamp(M_HEAD, lamps.head),
        "VehicleDRL" => lamp(M_DRL, lamps.head),
        "VehicleReverse" => lamp(M_REVERSE, lamps.reverse),
        _ => {}
    }
    if name == "VehiclePaint" {
        flags |= M_PAINT;
    }
    if blend {
        flags |= F_BLEND;
    }
    if matches!(name, "VehicleGlass" | "VehicleGlassTint" | "VehicleWindshield" | "VehicleWindshieldInner") {
        flags |= F_GLASS;
    }
    // Only bare, opaque parts can use the reserved finish lane. Keep explicit
    // glTF direction, coatings and transmission authoritative even in factor-only cooks.
    let brushed = brushed
        && flags == 0
        && role_of(name) == 0
        && m.alpha_mode() == gltf::material::AlphaMode::Opaque
        && pbr.metallic_factor() >= 0.85
        && emissive == [0.; 4]
        && m.emissive_texture().is_none()
        && !m.extensions().is_some_and(|ext| {
            ext.contains_key("KHR_materials_anisotropy")
                || ext.contains_key("KHR_materials_clearcoat")
                || ext.contains_key("KHR_materials_transmission")
                || ext.contains_key("KHR_materials_diffuse_transmission")
                || ext.contains_key("KHR_materials_unlit")
        });
    AgentMaterial {
        base: [bc[0], bc[1], bc[2], if blend { bc[3] } else { 1.0 }],
        emissive,
        params: [pbr.roughness_factor(), pbr.metallic_factor(), 0.0, 0.0],
        layer: -1,
        flags,
        rough_flatten: 0.0,
        thin_absorption: if brushed { eo_assets::glb::BRUSHED_FINISH } else { 0.0 },
    }
}

#[test]
fn brushed_vehicle_parts_keep_authored_optics_and_reserved_roles() {
    let doc = gltf::Gltf::from_slice(br#"{
        "asset":{"version":"2.0"},
        "materials":[
            {"name":"trim:brushed-stainless","pbrMetallicRoughness":{"metallicFactor":0.88}},
            {"name":"brushed-aluminium"},
            {"name":"trim:stainless"},
            {"name":"trim:brushed-metal","pbrMetallicRoughness":{"metallicFactor":0.0}},
            {"name":"VehiclePaint:brushed-metal"},
            {"name":"VehicleGlass:brushed-metal"},
            {"name":"VehicleChrome:brushed-metal"},
            {"name":"trim:brushed-metal","alphaMode":"BLEND"},
            {"name":"trim:brushed-metal","alphaMode":"MASK"},
            {"name":"trim:brushed-metal","emissiveFactor":[0.1,0.0,0.0]},
            {"name":"trim:brushed-metal","extensions":{"KHR_materials_anisotropy":{"anisotropyStrength":0.7}}},
            {"name":"trim:brushed-metal","extensions":{"KHR_materials_clearcoat":{"clearcoatFactor":0.8}}},
            {"name":"trim:brushed-metal","extensions":{"KHR_materials_transmission":{"transmissionFactor":0.4}}}
        ]
    }"#).unwrap();
    let lamps = LampColours { head: [1.; 3], tail: [1.; 3], brake: [1.; 3], reverse: [1.; 3], indicator: [1.; 3] };
    for (i, source) in doc.materials().enumerate() {
        let m = material_of(&source, &lamps);
        let expected = if i < 2 { eo_assets::glb::BRUSHED_FINISH } else { 0. };
        assert_eq!(m.thin_absorption, expected, "material {i} {:?}", source.name());
        assert_eq!(m.params[1], source.pbr_metallic_roughness().metallic_factor());
    }
}

// ---- (`--car-materials`) what each material is, for the cars' own shading
// (eo-render agents_draw.wgsl `ag_car_*`), and the plates' own coordinates.

/// The material's role sits in these bits of its flags (above the agent
/// flags `M_*`, below nothing draw.wgsl reads): 0 none (as before).
/// A steady amber marker or identification lamp at the front of a truck (49 CFR 571.108,
/// table I-a): lit with the tail lamps, amber, not brightened by the brake and no rear
/// lamp (`automotive.rs` gives it by the part's finish name, `marker-orange` on a
/// VehicleTaillamp part).
pub const M_MARKER: u32 = 1 << 18;
pub const M_ROLE_SHIFT: u32 = 20;
pub const M_ROLE_MASK: u32 = 0xf << M_ROLE_SHIFT;
/// VehicleGlass: the windscreen, side and rear glass.
pub const ROLE_GLASS: u32 = 1;
/// VehicleGlassTint: privacy glass (darker).
pub const ROLE_GLASS_TINT: u32 = 2;
/// VehicleTyre.
pub const ROLE_TYRE: u32 = 3;
/// VehiclePlate: the licence plates (their texture coordinates are the
/// plate's own, 0..1 across as the plate is read and 0..1 up).
pub const ROLE_PLATE: u32 = 4;
/// VehicleChrome, VehicleMirror.
pub const ROLE_CHROME: u32 = 5;
/// The clear and coloured covers over the lamps (`*Lens*`).
pub const ROLE_LENS: u32 = 6;
/// The cabin: VehicleInterior, VehicleInteriorTrim, the seats, the floor and the screen.
pub const ROLE_INTERIOR: u32 = 7;
/// The wheels: VehicleAlloy, VehicleAlloyDark, VehicleWheelSteel.
pub const ROLE_WHEEL: u32 = 8;
/// The black plastics: VehicleTrimBlack, VehicleTrimGloss, VehicleTrimSatin.
pub const ROLE_TRIM: u32 = 9;
/// VehicleLampReflector: the chrome bowls inside the lamps.
pub const ROLE_REFLECTOR: u32 = 10;
/// VehicleEmergencyBlue, VehicleEmergencyRed: a patrol car's light bar.
pub const ROLE_EMERGENCY: u32 = 11;
/// VehicleBrakeDisc, VehicleCaliper.
pub const ROLE_BRAKE: u32 = 12;
/// The liveries (`VehicleLivery*`): body panels painted in a fixed colour.
pub const ROLE_LIVERY: u32 = 13;
/// (`--car-panels`) A badge: a `Badge_*` emblem in VehicleChrome, thin across
/// its face (eo-render agents_draw.wgsl `ag_car_badge`); its texture
/// coordinates are its own disc's, as a plate's are (`cook_body_opts`).
pub const ROLE_BADGE: u32 = 14;
/// Bump when `role_of`, the plates' coordinates, the normals' refinement or
/// the contact shapes change (part of the library's cache key).
pub const CAR_MATERIALS_VERSION: u32 = 5;
/// Bump when the panels' normal filter or the badges change (`--car-panels`;
/// part of the library's cache key with it).
pub const CAR_PANELS_VERSION: u32 = 1;

/// (`--car-panels`) The paint's normal filter (`filter_panel_normals`): a
/// neighbour within this radius (m) is averaged in, weighted by its share of
/// the surface and a Gaussian of this sigma (m), unless its normal turns from
/// the vertex's by more than the crease (degrees): a character line, a panel's
/// edge or a fillet tighter than that keeps its turn.
pub const PANEL_FILTER_RADIUS_M: f32 = 0.1;
pub const PANEL_FILTER_SIGMA_M: f32 = 0.05;
pub const PANEL_FILTER_CREASE_DEG: f32 = 20.0;

/// (`--car-panels`) The bodies' panels pulled taut: each selected vertex's
/// normal the area-weighted Gaussian mean of the normals round it on the same
/// side of every crease (`PANEL_FILTER_*`). The fleet's bodies are panel-cut
/// meshes of a few centimetres' tessellation whose vertex normals wander from
/// a smooth surface's by a degree or two (vertex to vertex; up to 6 degrees on
/// a boot lid), which a lacquer mirrors at twice the angle: the street's
/// reflection broke into patches across a door, and the panels read as
/// crumpled under a low sun. The mean over a few centimetres keeps every
/// curvature wider than the radius (a panel's crown, a wheel arch's flare) and
/// every crease past the threshold, and drops the tessellation's wander.
/// `areas` is each vertex's share of its triangles' area; a vertex with no
/// neighbour on its side (or no area round it) keeps its normal.
pub fn filter_panel_normals(positions: &[Vec3], normals: &mut [Vec3], areas: &[f32], select: &[bool]) {
    let r = PANEL_FILTER_RADIUS_M;
    let cos_crease = PANEL_FILTER_CREASE_DEG.to_radians().cos();
    let inv_2s2 = 1.0 / (2.0 * PANEL_FILTER_SIGMA_M * PANEL_FILTER_SIGMA_M);
    let cell = |p: Vec3| ((p.x / r).floor() as i32, (p.y / r).floor() as i32, (p.z / r).floor() as i32);
    let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<u32>> = std::collections::HashMap::new();
    for (i, p) in positions.iter().enumerate() {
        if select[i] {
            grid.entry(cell(*p)).or_default().push(i as u32);
        }
    }
    let source: Vec<Vec3> = normals.to_vec();
    for i in 0..positions.len() {
        if !select[i] || source[i] == Vec3::ZERO {
            continue;
        }
        let (p, n) = (positions[i], source[i]);
        let c = cell(p);
        let mut sum = Vec3::ZERO;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(list) = grid.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) else { continue };
                    for &j in list {
                        let j = j as usize;
                        let d2 = (positions[j] - p).length_squared();
                        if d2 > r * r || source[j].dot(n) < cos_crease {
                            continue;
                        }
                        sum += source[j] * (areas[j] * (-d2 * inv_2s2).exp());
                    }
                }
            }
        }
        if sum.length_squared() > 0.0 {
            normals[i] = sum.normalize();
        }
    }
}

/// A triangle with one or two corner normals past 90 degrees from its face is shaded
/// black in jagged patches (the fragment stage turns a normal that looks away, per pixel).
/// Some files have them where a sheet folds (the studio delivery van's paint: 206
/// triangles, the fleet sedan's: none). The corners on the fewer side get a vertex of their
/// own, after the file's, with the others' mean normal. A triangle whose three corners
/// agree is left alone, and so are the wheels (their vertices must stay rigid). Returns how
/// many vertices were added.
pub fn mend_normals(body: &mut CookedBody) -> usize {
    let before = body.vertices.len();
    let mut made: std::collections::HashMap<(u32, [i8; 4]), u32> = Default::default();
    for t in body.opaque.chunks_exact_mut(3) {
        let v = [0, 1, 2].map(|k| body.vertices[t[k] as usize]);
        if (1..=8).contains(&((v[0].tag >> 16) & 0xff)) {
            continue;
        }
        let p = v.map(|v| Vec3::from(v.pos));
        let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let n = v.map(|v| unpack_normal_fine(v.normal));
        let back = n.map(|n| n.dot(face) < 0.0);
        let backs = back.iter().filter(|b| **b).count();
        if face == Vec3::ZERO || backs == 0 || backs == 3 {
            continue;
        }
        let odd = backs == 1; // the side the lone corner is on
        let mean = (0..3).filter(|&k| back[k] != odd).fold(Vec3::ZERO, |s, k| s + n[k]).normalize_or_zero();
        if mean == Vec3::ZERO {
            continue;
        }
        let normal = pack_normal_fine(mean);
        for k in (0..3).filter(|&k| back[k] == odd) {
            t[k] = *made.entry((t[k], normal)).or_insert_with(|| {
                body.vertices.push(AgentVertex { normal, ..v[k] });
                body.vertices.len() as u32 - 1
            });
        }
    }
    body.vertices.len() - before
}

/// Paint sheets this far through the skin, or closer behind it than `INNER_UNDER_M`, are hidden.
const INNER_THROUGH_M: f32 = 0.04;
const INNER_UNDER_M: f32 = 0.005;

/// A body's inner paint sheet (the inward side of a panel) that comes through the outer
/// skin, or lies flush under it, draws as dark jagged triangles on the paint (the studio
/// delivery van: roof header, pillar foot, front wing). Each such triangle is collapsed to
/// its first corner: it draws nothing, and every index keeps its place for the masks and the
/// dent cuts. From inside, the outer sheet shows there, in the same paint. "Inward" and
/// "outward" are judged from the body's long axis, and both sheets must be paint of the same
/// moving part with opposed normals; the wheels are left alone. Returns how many were hidden.
pub fn hide_inner_paint(body: &mut CookedBody) -> usize {
    const CELL: f32 = 0.1;
    let paint: Vec<bool> = body.material_names.iter().map(|n| n.starts_with("VehiclePaint") || n.starts_with("VehicleLivery")).collect();
    let (min, max) = (Vec3::from(body.min), Vec3::from(body.max));
    let height = min.y + 0.4 * (max.y - min.y);
    let (rear, front) = (min.z + 1.0, (max.z - 1.0).max(min.z + 1.0));
    let cell = |p: Vec3| (p / CELL).floor().as_ivec3();
    // (triangle, corners, normal, part)
    let (mut inner, mut outer) = (vec![], vec![]);
    for (i, t) in body.opaque.chunks_exact(3).enumerate() {
        let v = [0, 1, 2].map(|k| body.vertices[t[k] as usize]);
        let part = (v[0].tag >> 16) & 0xff;
        if (1..=8).contains(&part) || !paint.get((v[0].tag & 0xffff) as usize).copied().unwrap_or(false) {
            continue;
        }
        let p = v.map(|v| Vec3::from(v.pos));
        let n = v.iter().fold(Vec3::ZERO, |s, v| s + unpack_normal_fine(v.normal)).normalize_or_zero();
        let c = (p[0] + p[1] + p[2]) / 3.0;
        let away = n.dot((c - Vec3::new(0.0, height, c.z.clamp(rear, front))).normalize_or_zero());
        if away < -0.25 {
            inner.push((i, p, n, part));
        } else if away > 0.25 {
            outer.push((i, p, n, part));
        }
    }
    let mut grid: std::collections::HashMap<glam::IVec3, Vec<u32>> = Default::default();
    for (k, o) in outer.iter().enumerate() {
        let (a, b) = (cell(o.1[0].min(o.1[1]).min(o.1[2])), cell(o.1[0].max(o.1[1]).max(o.1[2])));
        for x in a.x..=b.x {
            for y in a.y..=b.y {
                for z in a.z..=b.z {
                    grid.entry(glam::IVec3::new(x, y, z)).or_default().push(k as u32);
                }
            }
        }
    }
    let mut hidden = 0;
    for &(i, p, n, part) in &inner {
        let c = (p[0] + p[1] + p[2]) / 3.0;
        // its middle, near its corners and on its edges
        let samples = [c, p[0].lerp(c, 0.1), p[1].lerp(c, 0.1), p[2].lerp(c, 0.1), (p[0] + p[1]) * 0.5, (p[1] + p[2]) * 0.5, (p[2] + p[0]) * 0.5];
        // whether the skin crosses the line through `s`, `under` outward of it to `INNER_THROUGH_M` inward
        let skin = |s: Vec3, under: f32| {
            let (from, to) = (s - n * under, s + n * INNER_THROUGH_M);
            let (a, b) = (cell(from.min(to)), cell(from.max(to)));
            (a.x..=b.x).any(|x| {
                (a.y..=b.y).any(|y| {
                    (a.z..=b.z).any(|z| {
                        grid.get(&glam::IVec3::new(x, y, z)).is_some_and(|list| {
                            list.iter().any(|&k| {
                                let o = &outer[k as usize];
                                o.3 == part && o.2.dot(n) < -0.7 && segment_meets(from, to, o.1)
                            })
                        })
                    })
                })
            })
        };
        // the sheet comes through or lies flush somewhere, and has skin over or under most of
        // it: one that reaches past the skin's edge (a window frame) is left
        if samples.iter().any(|&s| skin(s, INNER_UNDER_M)) && samples.iter().filter(|&&s| skin(s, INNER_THROUGH_M)).count() >= 5 {
            body.opaque[3 * i + 1] = body.opaque[3 * i];
            body.opaque[3 * i + 2] = body.opaque[3 * i];
            hidden += 1;
        }
    }
    hidden
}

/// Whether the segment meets the triangle, from either side.
fn segment_meets(from: Vec3, to: Vec3, t: [Vec3; 3]) -> bool {
    let (d, e1, e2) = (to - from, t[1] - t[0], t[2] - t[0]);
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-12 {
        return false;
    }
    let s = from - t[0];
    let u = s.dot(h) / det;
    let q = s.cross(e1);
    let (v, along) = (d.dot(q) / det, e2.dot(q) / det);
    u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001 && (0.0..=1.0).contains(&along)
}

/// Whether a node is a badge's emblem (`ROLE_BADGE`): a `Badge_*` mesh thin
/// across its face (its own z under a quarter of its width and height), not a
/// bar or a band.
fn badge_disc(name: &str, lo: Vec3, hi: Vec3) -> bool {
    let size = hi - lo;
    name.starts_with("Badge_") && size.z < 0.25 * size.x.min(size.y) && size.x > 0.0 && size.y > 0.0
}

/// The role of a fleet material by its name (0: none of the roles).
pub fn role_of(name: &str) -> u32 {
    match name {
        "VehicleGlass" | "VehicleWindshield" | "VehicleWindshieldInner" => ROLE_GLASS,
        "VehicleGlassTint" => ROLE_GLASS_TINT,
        "VehicleTyre" => ROLE_TYRE,
        "VehiclePlate" => ROLE_PLATE,
        "VehicleChrome" | "VehicleMirror" => ROLE_CHROME,
        "VehicleInterior" | "VehicleInteriorTrim" | "VehicleSeatInsert" | "VehicleSeatFabric" | "VehicleFloor" | "VehicleScreen" => ROLE_INTERIOR,
        "VehicleAlloy" | "VehicleAlloyDark" | "VehicleWheelSteel" => ROLE_WHEEL,
        "VehicleTrimBlack" | "VehicleTrimGloss" | "VehicleTrimSatin" => ROLE_TRIM,
        "VehicleLampReflector" => ROLE_REFLECTOR,
        "VehicleEmergencyBlue" | "VehicleEmergencyRed" => ROLE_EMERGENCY,
        "VehicleBrakeDisc" | "VehicleCaliper" => ROLE_BRAKE,
        n if n.starts_with("VehicleLivery") => ROLE_LIVERY,
        n if n.contains("Lens") => ROLE_LENS,
        _ => 0,
    }
}

/// A reflex reflector named as a lamp's part ("VehicleIndicator | reflector"): it takes the
/// lamp's slot, and under `--true-sources` sends out nothing of its own (agents_draw.wgsl).
pub fn reflex_flag(source: &str, flags: u32) -> u32 {
    let lamp = flags & (M_TAIL | M_BRAKE | M_INDICATOR | M_HEAD | M_DRL | M_REVERSE) != 0;
    if lamp && source.split(" | ").skip(1).any(|w| w == "reflector") { crate::M_REFLEX } else { 0 }
}

/// The role a material's flags carry (0: none, or a library cooked without `--car-materials`).
pub fn role_of_flags(flags: u32) -> u32 {
    (flags & M_ROLE_MASK) >> M_ROLE_SHIFT
}

/// Preserve the authored visible transmission at normal incidence. The generic glass
/// shader otherwise gives these thin side windows the opacity of architectural glazing.
pub fn cabin_windows(body: &mut CookedBody) {
    for (m, name) in body.materials.iter_mut().zip(&body.material_names) {
        if matches!(name.split('@').next(), Some("VehicleGlass" | "VehicleGlassTint" | "VehicleWindshield" | "VehicleWindshieldInner")) {
            m.flags |= crate::F_THIN_GLASS;
            m.thin_absorption = m.base[3];
            // A clear pane reflects light specularly and has negligible diffuse return.
            m.base[..3].fill(0.0);
            m.params[0] = 0.06;
        }
    }
}

/// Parse a verified body GLB.
pub fn cook_body(bytes: &[u8], lamps: &LampColours) -> Result<CookedBody> {
    cook_body_with(bytes, lamps, false)
}

/// `cook_body_opts` without the panels.
pub fn cook_body_with(bytes: &[u8], lamps: &LampColours, car_materials: bool) -> Result<CookedBody> {
    cook_body_opts(bytes, lamps, car_materials, false)
}

/// `cook_body`, and with `car_materials` (`--car-materials`) each material's
/// role in its flags (`role_of`) and each licence plate's own coordinates in
/// its vertices' texture coordinates: u 0..1 across the plate as it is read
/// (left to right seen from in front of it: the front plate's +x, the rear
/// plate's -x, the body's +x being its left flank), v 0..1 bottom to top,
/// from the plate mesh's own bounds (every fleet plate is a 12 x 6 in box).
/// With `panels` too (`--car-panels`) the paint's normals are filtered
/// (`filter_panel_normals`) and each badge's emblem (`badge_disc`) takes the
/// badge role in a material of its own, its disc's coordinates in its uv.
pub fn cook_body_opts(bytes: &[u8], lamps: &LampColours, car_materials: bool, panels: bool) -> Result<CookedBody> {
    cook_rigged(bytes, lamps, car_materials, panels, false, false)
}

pub(crate) fn cook_bicycle(bytes: &[u8], lamps: &LampColours, materials: bool) -> Result<CookedBody> {
    cook_rigged(bytes, lamps, materials, false, true, false)
}

pub(crate) fn cook_rigged(bytes: &[u8], lamps: &LampColours, car_materials: bool, panels: bool, bicycle: bool, transmission: bool) -> Result<CookedBody> {
    cook_with_parts(bytes, lamps, car_materials, panels, bicycle, transmission, &[], false)
}

pub(crate) fn cook_with_parts(bytes: &[u8], lamps: &LampColours, car_materials: bool, panels: bool, bicycle: bool, transmission: bool, parts: &[u32], finishes: bool) -> Result<CookedBody> {
    cook_model(bytes, lamps, car_materials, panels, bicycle, transmission, parts, VehicleMaps::Embedded, finishes)
}

pub(crate) fn cook_workshop(bytes:&[u8], lamps:&LampColours, opts:crate::library::CookOptions, parts:&[u32], id: &str) -> Result<CookedBody> {
    cook_model(bytes, lamps, opts.car_materials, opts.car_panels, false, opts.gltf_transmission,
        parts, VehicleMaps::Workshop(id), opts.vehicle_materials.is_some())
}

enum VehicleMaps<'a> {
    Workshop(&'a str),
    Disabled,
    Embedded,
    Verified(&'a std::path::Path, &'a mut Vec<eo_assets::material_extensions::ExternalImage>),
}

pub(crate) fn cook_fleet(
    bytes: &[u8], lamps: &LampColours, opts: crate::library::CookOptions,
    directory: &std::path::Path, images: &mut Vec<eo_assets::material_extensions::ExternalImage>,
) -> Result<CookedBody> {
    let maps = if opts.gltf_materials && !opts.gltf_factors_only {
        VehicleMaps::Verified(directory, images)
    } else {
        VehicleMaps::Disabled
    };
    // (`--walk-in-vehicles`) a walked vehicle's door leaves as parts that turn
    let parts = if opts.walk_doors { crate::walk_doors::node_parts(bytes) } else { vec![] };
    let mut body = cook_model(bytes, lamps, opts.car_materials, opts.car_panels, false, opts.gltf_transmission, &parts, maps, opts.vehicle_materials.is_some())?;
    if !opts.gltf_materials { body.extensions.clear(); }
    if opts.cabin_windows { cabin_windows(&mut body); }
    if opts.high_stop { crate::automotive::high_stop::add(&mut body); }
    Ok(body)
}

fn cook_model(
    bytes: &[u8], lamps: &LampColours, car_materials: bool, panels: bool,
    bicycle: bool, transmission: bool, parts: &[u32], maps: VehicleMaps<'_>, finishes: bool,
) -> Result<CookedBody> {
    let panels = panels && car_materials;
    let gltf = eo_assets::material_extensions::parse_glb(bytes).map_err(|e| anyhow!("glTF parse: {e}"))?;
    let blob = gltf.blob.as_deref();
    let doc = &gltf.document;
    let mut out = CookedBody::default();
    let mut plate_fits = None;
    let reader = || eo_assets::material_extensions::MapReader::new(doc, blob.unwrap_or_default());
    let private_atlas = !parts.is_empty() && matches!(maps, VehicleMaps::Embedded);
    use crate::automotive::registration::Source;
    let registration = match maps {
        VehicleMaps::Workshop(id) => Some(Source::Workshop(id)),
        VehicleMaps::Verified(..) | VehicleMaps::Disabled => Some(Source::Fleet),
        VehicleMaps::Embedded if private_atlas => Some(Source::Coupe),
        VehicleMaps::Embedded => None,
    };
    if let Some(kind) = registration {
        kind.check(doc)?;
    }
    out.workshop_pigment = matches!(maps, VehicleMaps::Workshop(_));
    let mut images = match maps {
        VehicleMaps::Disabled => None,
        VehicleMaps::Verified(directory, pins) => Some(reader().verified(directory, pins)),
        // The local coupe binds its packed paint atlas through a dedicated sampler.
        VehicleMaps::Embedded if !parts.is_empty() => Some(reader().extensions_only()),
        VehicleMaps::Embedded | VehicleMaps::Workshop(_) => Some(reader()),
    };
    // A car file with names that are not ours gets roles and finishes for those parts
    // (`automotive::detect`); a file named our way is not looked at.
    let workshop_id = match registration {
        Some(Source::Workshop(id)) => Some(id),
        _ => None,
    };
    let detected = match registration {
        Some(Source::Fleet | Source::Workshop(_)) if crate::automotive::detect::has_foreign_names(doc, workshop_id) => {
            Some(crate::automotive::detect::detect(doc, blob.unwrap_or_default(), workshop_id)?)
        }
        _ => None,
    };
    let mut mat_index: BTreeMap<usize, u32> = BTreeMap::new();
    let default_mat = AgentMaterial { base: [0.5, 0.5, 0.5, 1.0], params: [0.6, 0.0, 0.0, 0.0], layer: -1, ..Default::default() };
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).ok_or_else(|| anyhow!("no scene"))?;
    // (node, parent world, moving-part tag inherited)
    let mut stack: Vec<(gltf::Node, Mat4, u32)> = scene.nodes().map(|n| (n, Mat4::IDENTITY, 0)).collect();
    let (mut mn, mut mx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut steer_sum = Vec3::ZERO;
    let mut steer_cnt = 0u32;
    // (`--car-panels`) each vertex's normal before its packing, for the panels' filter
    let mut normals_f: Vec<Vec3> = vec![];
    // the driver's seat comes up to the wheel (seat_slide.rs); only its mesh, not its anchor
    if parts.is_empty() && !bicycle && doc.nodes().any(|n| n.name() == Some("Seat_FL")) {
        let model = crate::vehicle_rig::Model::read(bytes)?;
        out.seat_slide = crate::seat_slide::of(&model);
        out.floor_drop = crate::seat_slide::floor_drop(&model, out.seat_slide);
    }
    // (CM8) each primitive's first corner in the masks' order, and where its indices go
    let corner_bases = crate::automotive::masks::corner_bases(doc);
    let mut corner_runs = corner_bases.as_ref().map(|_| Vec::new());
    while let Some((node, parent, inherited)) = stack.pop() {
        let mut world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        let name = node.name().unwrap_or("");
        if name == "Seat_FL" || (name == "Handle_FL" && inherited == PART_DRIVER_DOOR) {
            // Most seats have a cushion-frame parent. The bus stores its cushion in body space.
            let at = node.mesh().and_then(|mesh| {
                let bounds = mesh.primitives().next()?.bounding_box();
                let a = Vec3::from_array(bounds.min);
                let b = Vec3::from_array(bounds.max);
                let centre = (a + b) * 0.5;
                Some(if name == "Seat_FL" { centre.with_y(b.y) } else { centre })
            }).unwrap_or(Vec3::ZERO);
            let mark = Some(world.transform_point3(at).to_array());
            if name == "Seat_FL" { out.driver_seat = mark; } else { out.driver_handle = mark; }
        }
        let mut part = inherited;
        if let Some(w) = WHEELS.iter().position(|w| *w == name) {
            out.pivots[w] = Some(world.transform_point3(Vec3::ZERO).to_array());
            part = 5 + w as u32; // steer-only until a Spin node below
        } else if let Some(w) = WHEELS.iter().position(|w| name == format!("{w}_Spin")) {
            part = 1 + w as u32;
        } else if (name == "Door_FL" || (name == "Door_FR" && doc.nodes().all(|n| n.name() != Some("Door_FL"))))
            && let Some(extras) = node.extras()
            && let Ok(hinge) = serde_json::from_str::<Hinge>(extras.get())
        {
            let axis = world.transform_vector3(Vec3::from_array(hinge.hinge_axis)).normalize_or_zero();
            let angle = hinge.open_sign * hinge.open_limit_radians;
            if axis.is_finite() && axis != Vec3::ZERO && angle.is_finite() && angle != 0.0 {
                let pivot = world.transform_point3(Vec3::ZERO);
                out.driver_door = Some(DriverDoor { axis: axis.to_array(), pivot_and_angle: pivot.extend(angle).to_array() });
                part = PART_DRIVER_DOOR;
            }
        } else if name == "Door_FR"
            && let Some(extras) = node.extras()
            && let Ok(hinge) = serde_json::from_str::<Hinge>(extras.get())
        {
            let axis = world.transform_vector3(Vec3::from_array(hinge.hinge_axis)).normalize_or_zero();
            let angle = hinge.open_sign * hinge.open_limit_radians;
            if axis.is_finite() && axis != Vec3::ZERO && angle.is_finite() && angle != 0.0 {
                let pivot = world.transform_point3(Vec3::ZERO);
                out.passenger_door = Some(DriverDoor { axis: axis.to_array(), pivot_and_angle: pivot.extend(angle).to_array() });
            }
        } else if name == "Seat_FL" {
            let p = world.transform_point3(Vec3::ZERO);
            if p.is_finite() && p.length_squared() > 1e-4 {
                out.driver_seat = Some(p.to_array());
            }
        } else if name == "Seat_FR" {
            let p = world.transform_point3(Vec3::ZERO);
            if p.is_finite() && p.length_squared() > 1e-4 {
                out.passenger_seat = Some(p.to_array());
            }
        }
        if let Some(&animated) = parts.get(node.index()).filter(|&&id| id != 0) {
            part = animated;
        }
        if bicycle {
            part = match name {
                "Crank_Spin" => crate::bicycle::CRANK,
                "Pedal_L" => crate::bicycle::PEDAL_LEFT,
                "Pedal_R" => crate::bicycle::PEDAL_RIGHT,
                "Wheel_FL" => crate::bicycle::FRONT_STEER,
                "Wheel_FL_Spin" => crate::bicycle::FRONT_SPIN,
                _ => part,
            };
        }
        // (`--car-openings`) every door, trunk and bonnet turns as its own part
        if parts.is_empty() && !bicycle && crate::occupants::openings::on() && let Some(p) = crate::occupants::openings::part_of(name) {
            part = p;
        }
        // the driver's moving parts (cockpit.rs), in a road car's own cook
        if parts.is_empty() && !bicycle {
            if part == 0 {
                part = crate::cockpit::part_of(name).unwrap_or(0);
            }
            if name.starts_with("Needle_") {
                let at = world.transform_point3(Vec3::ZERO);
                out.cockpit.dials.push(at);
                if let Some(k) = crate::cockpit::needle_of(name) {
                    out.cockpit.needles[k].0 = Some(at);
                }
                match name {
                    "Needle_Speedometer" => out.cockpit.speed = Some(at),
                    "Needle_RPM" => out.cockpit.rpm = Some(at),
                    _ => {}
                }
            }
        }
        if name == "Seat_FL" {
            world = Mat4::from_translation(out.seat_slide) * world;
        }
        for child in node.children() {
            stack.push((child, world, part));
        }
        if name.starts_with("shadow-proxy") {
            continue;
        }
        let Some(mesh) = node.mesh() else { continue };
        let is_steer_wheel = name == "SteeringWheel_Hub" || name == "SteeringWheel_Rim";
        let normal_m = Mat3::from_mat4(world).inverse().transpose();
        for p in mesh.primitives() {
            if p.mode() != gltf::mesh::Mode::Triangles {
                bail!("primitive mode {:?} is not supported (triangles only)", p.mode());
            }
            let reader = p.reader(|b| match b.source() {
                gltf::buffer::Source::Bin => blob,
                gltf::buffer::Source::Uri(_) => None,
            });
            let positions: Vec<[f32; 3]> = reader.read_positions().ok_or_else(|| anyhow!("primitive without POSITION"))?.collect();
            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|n| n.collect());
            if out.workshop_pigment {
                let valid = normals.as_ref().is_some_and(|ns| ns.len() == positions.len()
                    && ns.iter().all(|n| (Vec3::from(*n).length_squared() - 1.).abs() < 0.02));
                if !valid || positions.is_empty() || positions.iter().any(|p| !Vec3::from(*p).is_finite()) {
                    bail!("invalid positions or normals on {name}");
                }
                let uv = reader.read_tex_coords(0).ok_or_else(|| anyhow!("missing UV0 on {name}"))?;
                let mut uv = uv.into_f32();
                if uv.len() != positions.len() || uv.any(|v| !v[0].is_finite() || !v[1].is_finite()) {
                    bail!("invalid UV0 on {name}");
                }
            }
            // Preserve authored UV islands through the vehicle cook. Plates and
            // badges keep their dedicated local coordinates below.
            let uv0 = reader.read_tex_coords(0).map(|uv| {
                uv.into_f32()
                    .map(|pair| pair.map(|x| (x.clamp(0.0, 1.0) * 65535.0).round() as u16))
                    .collect::<Vec<_>>()
            });
            // (`--car-panels`) a badge's emblem: the chrome in a material of its own with the badge role
            let (mut plo, mut phi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for q in &positions {
                plo = plo.min(Vec3::from(*q));
                phi = phi.max(Vec3::from(*q));
            }
            let found = detected.as_ref()
                .and_then(|r| r.part(p.material().index()))
                .filter(|d| d.evidence != crate::automotive::detect::Evidence::Name)
                .and_then(|d| d.bound_name());
            let source = found.as_deref().unwrap_or_else(|| p.material().name().unwrap_or(""));
            let (semantic, preset) = match registration {
                Some(Source::Workshop(id)) => Source::Workshop(id).role(source),
                _ => crate::automotive::blender_slot(source),
            };
            let named = crate::automotive::SLOTS.iter().any(|s| s.0 == semantic);
            let recognized = finishes && named;
            let front = recognized && (matches!(semantic, "VehicleWindshield" | "VehicleWindshieldInner")
                || (semantic == "VehicleGlass" && matches!(crate::automotive::blender_slot(name).0, "VehicleWindshield")));
            let slot = if front && semantic != "VehicleWindshieldInner" { "VehicleWindshield" }
                // "Role@finish" is its role with the finishes off too: only the finish is left out
                else if recognized || (named && source.contains('@')) { semantic } else { crate::automotive::without_words(source) };
            let badge = panels && slot == "VehicleChrome" && badge_disc(name, plo, phi);
            // The plate and its registration stickers share a fitted mounting plane.
            // Leave the source UVs and all non-plate primitives in their original space.
            let mut world = world;
            let mut normal_m = normal_m;
            let mut mounted = false;
            if slot == "VehiclePlate" {
                let fits = match plate_fits {
                    Some(fits) => fits,
                    None => *plate_fits.insert(crate::automotive::decals::plate_fits(bytes)?),
                };
                if let Some(fit) = fits.iter().find(|f| f.node == node.index() && f.primitive == p.index()) {
                    let mount = fit.matrix()?;
                    world = mount * world;
                    normal_m = Mat3::from_mat4(mount).inverse().transpose() * normal_m;
                    mounted = true;
                }
            }
            let local = match p.material().index() {
                Some(i) if badge => *mat_index.entry(usize::MAX - 1 - i).or_insert_with(|| {
                    let mut m = material_of(&p.material(), lamps);
                    m.flags |= ROLE_BADGE << M_ROLE_SHIFT;
                    out.extensions.push(eo_assets::material_extensions::MaterialExtensions::read(&p.material()));
                    out.materials.push(m);
                    out.material_names.push(source.to_string());
                    out.materials.len() as u32 - 1
                }),
                Some(i) => *mat_index.entry(if front { i | (1 << (usize::BITS-2)) } else if dial_lit(name, &p.material()) { i | (1 << (usize::BITS-3)) } else { i }).or_insert_with(|| {
                    let mut m = material_named(&p.material(), lamps, slot);
                    // lit dial print and needles, at the gain of the project's own screens
                    // (car-finishes.json car/finish/screen-white)
                    if dial_lit(name, &p.material()) {
                        let c = p.material().pbr_metallic_roughness().base_color_factor();
                        m.emissive = [c[0] * 0.45, c[1] * 0.45, c[2] * 0.45, 0.0];
                    }
                    if recognized && matches!(slot, "VehicleGlass" | "VehicleGlassTint" | "VehicleWindshield" | "VehicleWindshieldInner" | "VehicleHeadlampLens" | "VehicleTaillampLens" | "VehicleIndicatorLens" | "VehicleReverseLens" | "VehicleInstrumentGlass") {
                        m.flags |= F_BLEND | F_GLASS | crate::F_THIN_GLASS;
                    }
                    // A tail or running light guide carries its optical ribbon in UV1, independent
                    // of the packed paint atlas. Plain lamps keep the LED pattern.
                    if m.flags & (M_TAIL | M_DRL) != 0 && reader.read_tex_coords(1).is_some() {
                        m.layer = LAMP_GUIDE_LAYER;
                    }
                    if car_materials {
                        m.flags |= role_of(slot) << M_ROLE_SHIFT;
                    }
                    m.flags |= reflex_flag(source, m.flags);
                    if source.starts_with("Vehicle") && source.contains(" | window frame") {
                        m.flags |= crate::M_WINDOW_FRAME;
                    }
                    out.extensions.push(eo_assets::material_extensions::MaterialExtensions::read(&p.material()));
                    out.materials.push(m);
                    out.material_names.push(if out.workshop_pigment && preset.is_some() && !source.contains('@') {
                        // An inferred finish keeps the texture's original pigment.
                        source.to_owned()
                    } else if recognized && let Some(preset) = preset {
                        format!("{slot}@{preset}")
                    } else { slot.to_owned() });
                    out.materials.len() as u32 - 1
                }),
                None => *mat_index.entry(usize::MAX).or_insert_with(|| {
                    out.extensions.push(Default::default());
                    out.materials.push(default_mat);
                    out.material_names.push(String::new());
                    out.materials.len() as u32 - 1
                }),
            };
            if let Some(images) = &mut images {
                if out.extension_maps.len() == local as usize {
                    out.extension_maps.push(images.read(&p.material())?);
                }
            }
            let maps = out.extension_maps.get(local as usize).map(Vec::as_slice).unwrap_or_default();
            let coords = |set| -> Result<_> {
                if !maps.iter().any(|m| m.uv_set == set) { return Ok(None); }
                Ok(Some(reader.read_tex_coords(set).ok_or_else(|| anyhow!("vehicle material map without UV{set}"))?.into_f32()))
            };
            let mut map_uv = coords(0)?;
            let mut map_uv1 = coords(1)?;
            if maps.iter().any(|m| m.alpha_cutoff >= 0. && m.kind == eo_assets::material_extensions::MapKind::BaseColor) {
                out.materials[local as usize].base[3] = p.material().pbr_metallic_roughness().base_color_factor()[3];
            }
            let metallic_map = maps.iter().any(|m| m.kind == eo_assets::material_extensions::MapKind::MetallicRoughness);
            if transmission && out.extensions[local as usize].optics[1] > 0.
                && (out.materials[local as usize].params[1] < 1. || metallic_map) {
                out.materials[local as usize].flags |= F_BLEND | F_GLASS;
            }
            if metallic_map && p.material().alpha_mode() == gltf::material::AlphaMode::Opaque
                && eo_assets::material_tags::height_depth_m(p.material().name().unwrap_or_default()) > 0.
            {
                out.materials[local as usize].flags |= crate::M_HEIGHT;
            }
            let blend = out.materials[local as usize].flags & F_BLEND != 0;
            // (`--car-materials`) a plate's own coordinates, from its mesh's bounds (before the node's transform).
            let plate = (car_materials && role_of_flags(out.materials[local as usize].flags) == ROLE_PLATE).then(|| {
                let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                for q in &positions {
                    lo = lo.min(Vec3::from(*q));
                    hi = hi.max(Vec3::from(*q));
                }
                (lo, (hi - lo).max(Vec3::splat(1e-4)), name.contains("Rear"))
            });
            let mut authored_uv = if out.materials[local as usize].layer == LAMP_GUIDE_LAYER {
                Some(reader.read_tex_coords(1).ok_or_else(|| anyhow!("missing tail guide UVs"))?.into_f32())
            } else if private_atlas && p.material().pbr_metallic_roughness().base_color_texture().is_some() {
                let mat = &mut out.materials[local as usize];
                mat.layer = crate::library::local_coupe::COUPE_ATLAS;
                let gltf = p.material();
                let depth = eo_assets::material_tags::height_depth_m(gltf.name().unwrap_or_default());
                if depth > 0. && gltf.alpha_mode() == gltf::material::AlphaMode::Opaque
                    && mat.flags & (F_GLASS | F_BLEND) == 0 && mat.thin_absorption == 0.
                    && gltf.pbr_metallic_roughness().metallic_roughness_texture().is_some()
                {
                    mat.flags |= crate::M_HEIGHT;
                    mat.thin_absorption = depth;
                }
                mat.params[2] = p.material().normal_texture().map_or(1., |t| t.scale());
                Some(reader.read_tex_coords(0).ok_or_else(|| anyhow!("missing coupe UVs"))?.into_f32())
            } else {
                None
            };
            let pane = front.then(|| {
                let mut lo = Vec3::splat(f32::MAX);
                let mut hi = Vec3::splat(f32::MIN);
                for pos in &positions {
                    let q = world.transform_point3(Vec3::from(*pos));
                    lo = lo.min(q); hi = hi.max(q);
                }
                (lo,(hi-lo).max(Vec3::splat(1e-4)))
            });
            let printed = crate::cockpit::prints(source, p.material().pbr_metallic_roughness().base_color_texture().is_some());
            let base = out.vertices.len() as u32;
            out.prims.push([node.index() as u32, p.index() as u32, base, positions.len() as u32]);
            for (i, p3) in positions.iter().enumerate() {
                let wp = world.transform_point3(Vec3::from(*p3));
                if mounted {
                    out.prims.mounted.push((out.vertices.len(), wp.to_array()));
                }
                mn = mn.min(wp);
                mx = mx.max(wp);
                if part == crate::cockpit::PART_STEERING_WHEEL {
                    out.cockpit.wheel.push(wp);
                }
                if parts.is_empty() && !bicycle {
                    if let Some(k) = crate::cockpit::needle_of(name) {
                        out.cockpit.needles[k].1.push(wp);
                    } else if printed {
                        out.cockpit.print.push(wp);
                    }
                }
                if parts.is_empty() && !bicycle && slot == "VehicleScreen" {
                    out.cockpit.screen(wp);
                }
                if is_steer_wheel {
                    steer_sum += wp;
                    steer_cnt += 1;
                }
                let n = normals.as_ref().map(|n| normal_m * Vec3::from(n[i])).unwrap_or(Vec3::Y);
                let uv = match plate {
                    _ if let Some((lo, span)) = pane => {
                        let q = (wp - lo) / span;
                        [q.x,q.y].map(|v| (v.clamp(0.,1.) * 65535.).round() as u16)
                    }
                    _ if authored_uv.is_some() => {
                        let uv = authored_uv.as_mut().and_then(Iterator::next).ok_or_else(|| anyhow!("short vehicle UVs"))?;
                        if !uv.iter().all(|v| v.is_finite()) { bail!("invalid vehicle UV"); }
                        uv.map(|v| (v.clamp(0., 1.) * 65535.).round() as u16)
                    }
                    Some((lo, size, rear)) => {
                        let u = (p3[0] - lo.x) / size.x;
                        let v = (p3[1] - lo.y) / size.y;
                        let u = if rear { 1.0 - u } else { u };
                        [(u.clamp(0.0, 1.0) * 65535.0).round() as u16, (v.clamp(0.0, 1.0) * 65535.0).round() as u16]
                    }
                    // (`--car-panels`) a badge's own disc, 0..1 across and up (before the node's transform)
                    None if badge => {
                        let size = (phi - plo).max(Vec3::splat(1e-4));
                        let u = (p3[0] - plo.x) / size.x;
                        let v = (p3[1] - plo.y) / size.y;
                        [(u.clamp(0.0, 1.0) * 65535.0).round() as u16, (v.clamp(0.0, 1.0) * 65535.0).round() as u16]
                    }
                    None => uv0.as_ref().map_or([0, 0], |coords| coords[i]),
                };
                // (`--car-materials`) the normal's residual in its spare byte.
                let normal = if car_materials { pack_normal_fine(n) } else { pack_normal(n) };
                if panels {
                    normals_f.push(n.normalize_or_zero());
                }
                if maps.is_empty() {
                    out.vertices.push(AgentVertex { pos: wp.to_array(), normal, uv, joints: [0; 4], weights: [0; 4], tag: tag(local, part) });
                    continue;
                }
                // Rigid meshes do not use skinning. Keep the full signed UV0 in
                // those two lanes so badges and licence plates retain their own UVs.
                let [u, v] = match &mut map_uv {
                    Some(coords) => coords.next().filter(|p| p.iter().all(|x| x.is_finite()))
                        .ok_or_else(|| anyhow!("invalid or truncated vehicle map coordinates"))?,
                    None => [0.; 2],
                };
                // For two sets, pack each into two signed halves. Only rigid
                // vehicles set bit 31. Character roles occupy bits 24..27.
                let (joints, weights, marker) = if let Some(second) = &mut map_uv1 {
                    let uv1 = second.next().filter(|p| p.iter().all(|x| x.is_finite()))
                        .ok_or_else(|| anyhow!("invalid or truncated vehicle map UV1"))?;
                    let half = |p: [f32; 2]| -> [u8; 4] {
                        bytemuck::cast(p.map(|x| crate::morphs::f32_to_f16(x.clamp(-65504., 65504.))))
                    };
                    (half([u,v]), half(uv1), 1 << 31)
                } else {
                    (u.to_le_bytes(), v.to_le_bytes(), 0)
                };
                out.vertices.push(AgentVertex { pos: wp.to_array(), normal, uv, joints, weights, tag: tag(local, part) | marker });
            }
            let indices: Vec<u32> = match reader.read_indices() {
                Some(ix) => ix.into_u32().map(|i| i + base).collect(),
                None => (0..positions.len() as u32).map(|i| i + base).collect(),
            };
            out.triangles += indices.len() as u32 / 3;
            if let (Some(runs), Some(bases)) = (&mut corner_runs, &corner_bases) {
                let start = if blend { out.glass.len() } else { out.opaque.len() } as u32;
                match bases.get(&(node.index(), p.index())) {
                    Some(&corner) => runs.push(CornerRun { glass: blend, start, count: indices.len() as u32, corner }),
                    None => corner_runs = None,
                }
            }
            if blend { out.glass.extend(indices) } else { out.opaque.extend(indices) }
        }
    }
    if out.vertices.is_empty() {
        bail!("body has no geometry");
    }
    if steer_cnt > 0 {
        out.steering_wheel = Some((steer_sum / steer_cnt as f32).to_array());
    }
    out.min = mn.to_array();
    out.max = mx.to_array();
    out.corner_runs = corner_runs;
    if panels {
        filter_body_panels(&mut out, &mut normals_f);
    }
    if !finishes {
        for (name, material) in out.material_names.iter().zip(&mut out.materials) {
            crate::automotive::keep_mirror_slot(name, material);
        }
    }
    Ok(out)
}

/// Synthesize a physically accurate A-pillar driver-door hinge fallback for any
/// vehicle body lacking an explicit `Door_FL` hinge extra in its GLB.
pub fn synthesize_driver_door(min: [f32; 3], max: [f32; 3], pivots: [Option<[f32; 3]>; 4]) -> DriverDoor {
    let h = (max[1] - min[1]).max(1.0);
    let fl_z = pivots[0].map(|p| p[2]).unwrap_or(max[2] * 0.58);
    let pivot_x = (max[0] * 0.94).max(0.75);
    let pivot_y = min[1].max(0.0) + h * 0.52;
    let pivot_z = fl_z * 0.56;
    DriverDoor {
        axis: [-0.05, 0.99875, 0.0],
        pivot_and_angle: [pivot_x, pivot_y, pivot_z, -1.15],
    }
}

/// Build complete `VehicleCabinMeta` (driver/passenger seats, steering wheel,
/// driver & passenger door hinges with A-pillar fallback, and outside door station)
/// from the finest available cooked LOD of a vehicle body.
pub fn cabin_meta_from_body(body: &CookedBody) -> VehicleCabinMeta {
    let h = (body.max[1] - body.min[1]).max(1.0);
    let driver_door = body
        .driver_door
        .unwrap_or_else(|| synthesize_driver_door(body.min, body.max, body.pivots));
    let passenger_door = body.passenger_door.unwrap_or(DriverDoor {
        axis: [-driver_door.axis[0], driver_door.axis[1], driver_door.axis[2]],
        pivot_and_angle: [
            -driver_door.pivot_and_angle[0],
            driver_door.pivot_and_angle[1],
            driver_door.pivot_and_angle[2],
            -driver_door.pivot_and_angle[3],
        ],
    });
    let driver_seat = body.driver_seat.unwrap_or([
        (body.max[0] * 0.40).clamp(0.32, 0.52),
        body.min[1].max(0.0) + h * 0.34,
        0.02,
    ]);
    let passenger_seat = body
        .passenger_seat
        .or(Some([-driver_seat[0], driver_seat[1], driver_seat[2]]));
    let steering_wheel = body.steering_wheel.unwrap_or([
        driver_seat[0],
        driver_seat[1] + 0.46,
        driver_seat[2] + 0.31,
    ]);
    let door_stand_offset = [
        body.max[0].max(driver_door.pivot_and_angle[0]) + 0.48,
        0.0,
        driver_seat[2] + 0.08,
    ];
    VehicleCabinMeta {
        driver_seat,
        passenger_seat,
        steering_wheel,
        driver_door_pivot: driver_door.pivot_and_angle,
        driver_door_axis: driver_door.axis,
        passenger_door_pivot: passenger_door.pivot_and_angle,
        passenger_door_axis: passenger_door.axis,
        door_stand_offset,
    }
}

/// (`--car-panels`) `filter_panel_normals` over a cooked body's paint (the
/// instance-painted material and the liveries, not a wheel's part), its
/// vertices' areas from the opaque triangles; the filtered normals packed as
/// `pack_normal_fine` packs them.
fn filter_body_panels(out: &mut CookedBody, normals: &mut [Vec3]) {
    let positions: Vec<Vec3> = out.vertices.iter().map(|v| Vec3::from(v.pos)).collect();
    let select: Vec<bool> = out
        .vertices
        .iter()
        .map(|v| {
            let m = &out.materials[(v.tag & 0xffff) as usize];
            (v.tag >> 16) & 0xff == 0 && (m.flags & M_PAINT != 0 || role_of_flags(m.flags) == ROLE_LIVERY)
        })
        .collect();
    let mut areas = vec![0f32; positions.len()];
    for t in out.opaque.chunks_exact(3) {
        let (a, b, c) = (positions[t[0] as usize], positions[t[1] as usize], positions[t[2] as usize]);
        let third = (b - a).cross(c - a).length() / 6.0;
        for &i in t {
            areas[i as usize] += third;
        }
    }
    filter_panel_normals(&positions, normals, &areas, &select);
    for (i, v) in out.vertices.iter_mut().enumerate() {
        if select[i] {
            v.normal = pack_normal_fine(normals[i]);
        }
    }
}

/// (`--car-contact`) The boxes a body's occlusion of the street round it is
/// reckoned from (eo-render agents_contact.wgsl), in the body frame, metres:
/// the lower body from its underside to the beltline, the upper body (the
/// glasshouse, a van's or a truck's box) from there to the roof, and the
/// tyres' width.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactShape {
    /// Half the lower body's width (without the mirrors).
    pub lower_half_w: f32,
    /// The underside's height between the axles.
    pub clearance: f32,
    /// The lower body's ends along z (tail, nose).
    pub z0: f32,
    pub z1: f32,
    /// The beltline: the foot of the side glass.
    pub belt: f32,
    /// Half the upper body's width, its ends along z and its top.
    pub upper_half_w: f32,
    pub uz0: f32,
    pub uz1: f32,
    pub top: f32,
    /// Half a tyre's width.
    pub tyre_half_w: f32,
}

/// The `p` quantile (0..1) of `v` (sorted in place); `d` when empty.
fn quantile(v: &mut [f32], p: f32, d: f32) -> f32 {
    if v.is_empty() {
        return d;
    }
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * p).round() as usize]
}

/// The occluder boxes of a cooked body (`ContactShape`), from its vertices by
/// material: the body is every part that is not a wheel part, glass, a
/// mirror or the cabin. Quantiles, not extremes, so a stray vertex (an
/// aerial, a mirror stalk, an exhaust tip) does not widen a box.
pub fn contact_shape(b: &CookedBody) -> ContactShape {
    let name = |v: &AgentVertex| b.material_names.get((v.tag & 0xffff) as usize).map(String::as_str).unwrap_or("");
    let wheel = |v: &AgentVertex| (v.tag >> 16) & 0xff != 0;
    let glass = |n: &str| n == "VehicleGlass" || n == "VehicleGlassTint";
    let cabin = |n: &str| role_of(n) == ROLE_INTERIOR || n == "VehicleMirror";
    let (lo, hi) = (Vec3::from(b.min), Vec3::from(b.max));
    let (zc, len, height) = ((lo.z + hi.z) * 0.5, (hi.z - lo.z).max(0.5), hi.y.max(0.5));
    let body: Vec<&AgentVertex> = b.vertices.iter().filter(|v| !wheel(v) && !glass(name(v)) && !cabin(name(v))).collect();
    let mut under: Vec<f32> = body.iter().filter(|v| (v.pos[2] - zc).abs() < 0.25 * len).map(|v| v.pos[1]).collect();
    let clearance = quantile(&mut under, 0.01, 0.18 * height.min(1.5)).max(0.05);
    // (a low quantile: a bus's door glass reaches far below its windows)
    let mut glass_y: Vec<f32> = b.vertices.iter().filter(|v| glass(name(v))).map(|v| v.pos[1]).collect();
    let belt = quantile(&mut glass_y, 0.05, 0.55 * height).clamp(clearance + 0.2, height - 0.1);
    let mut lx: Vec<f32> = body.iter().filter(|v| v.pos[1] < belt).map(|v| v.pos[0].abs()).collect();
    let mut lz: Vec<f32> = body.iter().filter(|v| v.pos[1] < belt).map(|v| v.pos[2]).collect();
    let lower_half_w = quantile(&mut lx, 0.99, hi.x.abs().max(lo.x.abs()) * 0.9);
    let (z0, z1) = (quantile(&mut lz, 0.005, lo.z), quantile(&mut lz, 0.995, hi.z));
    let upper: Vec<&AgentVertex> = b.vertices.iter().filter(|v| !wheel(v) && !cabin(name(v)) && v.pos[1] > belt + 0.05).collect();
    let mut ux: Vec<f32> = upper.iter().map(|v| v.pos[0].abs()).collect();
    let mut uz: Vec<f32> = upper.iter().map(|v| v.pos[2]).collect();
    let mut uy: Vec<f32> = upper.iter().map(|v| v.pos[1]).collect();
    let upper_half_w = quantile(&mut ux, 0.95, lower_half_w * 0.85).min(lower_half_w);
    let (uz0, uz1) = (quantile(&mut uz, 0.01, z0 + 0.3 * len), quantile(&mut uz, 0.99, z1 - 0.3 * len));
    let top = quantile(&mut uy, 0.995, height).max(belt + 0.1);
    let mut tx: Vec<f32> = b.vertices.iter().filter(|v| name(v) == "VehicleTyre").map(|v| v.pos[0].abs()).collect();
    let tyre_half_w = if tx.is_empty() { 0.11 } else { ((quantile(&mut tx, 1.0, 0.0) - quantile(&mut tx, 0.0, 0.0)) * 0.5).clamp(0.06, 0.25) };
    ContactShape { lower_half_w, clearance, z0, z1, belt, upper_half_w, uz0, uz1, top, tyre_half_w }
}

/// `ContactShape` as the GPU model carries it (`GpuModel::pad` and the
/// wheels' spare w; eo-render agents_contact.wgsl `ag_ct_shape`): pairs of
/// signed millimetres in the pad words (lower half width and clearance, the
/// lower ends, the beltline and the upper half width, the upper ends), the
/// top in wheel 0's w and the tyres' half width in wheel 1's.
pub fn contact_words(s: &ContactShape) -> ([u32; 4], [f32; 2]) {
    let mm = |a: f32, b: f32| {
        let q = |x: f32| ((x * 1000.0).round().clamp(-32767.0, 32767.0) as i16) as u16 as u32;
        q(a) | (q(b) << 16)
    };
    ([mm(s.lower_half_w, s.clearance), mm(s.z0, s.z1), mm(s.belt, s.upper_half_w), mm(s.uz0, s.uz1)], [s.top, s.tyre_half_w])
}

/// (`--car-lamps`) Where a body's rear lamps are: the area-weighted centre of
/// its tail and brake lamp faces (`M_TAIL`, `M_BRAKE`) behind `mid_z`, x as the
/// distance from the centre line (the left lamp; the right one mirrors it), y
/// up, z along, metres in the body frame. `parts` yields the full level's
/// triangles, three vertices each with its material's flags. None for a body
/// without rear lamps.
pub fn rear_lamp<'a>(parts: impl Iterator<Item = (&'a AgentVertex, u32)>, mid_z: f32) -> Option<[f32; 3]> {
    lamp_centre(&lamp_faces(parts), M_TAIL | M_BRAKE, mid_z, false)
}

/// The same for the headlamps, ahead of `mid_z`: the lit `M_HEAD` faces (the
/// projectors and reflector elements), else the running lamps' (`M_DRL`). The
/// highest group found on both flanks: fog lamps sit under the headlamps, a
/// spotlight on one side only.
pub fn head_lamp<'a>(parts: impl Iterator<Item = (&'a AgentVertex, u32)>, mid_z: f32) -> Option<[f32; 3]> {
    let faces = lamp_faces(parts);
    lamp_centre(&faces, M_HEAD, mid_z, true).or_else(|| lamp_centre(&faces, M_DRL, mid_z, true))
}

/// A lamp face: its material's flags, area (m^2) and centre.
fn lamp_faces<'a>(parts: impl Iterator<Item = (&'a AgentVertex, u32)>) -> Vec<(u32, f64, [f64; 3])> {
    let mut parts = parts;
    let mut out = Vec::new();
    while let (Some(a), Some(b), Some(c)) = (parts.next(), parts.next(), parts.next()) {
        if a.1 & (M_TAIL | M_BRAKE | M_HEAD | M_DRL) == 0 {
            continue;
        }
        let [p, q, r] = [a.0, b.0, c.0].map(|v| Vec3::from(v.pos));
        let area = f64::from((q - p).cross(r - p).length()) * 0.5;
        if area > 0.0 {
            out.push((a.1, area, ((p + q + r) / 3.0).to_array().map(f64::from)));
        }
    }
    out
}

/// The centre of the biggest lamp of `mask` on a flank at one end: faces off the
/// centre line (not the high-mounted stop lamp), grouped where their heights are
/// within `LAMP_GAP_M`, the group of the most area (not the roof's small markers).
fn lamp_centre(faces: &[(u32, f64, [f64; 3])], mask: u32, mid_z: f32, front: bool) -> Option<[f32; 3]> {
    const LAMP_GAP_M: f64 = 0.3;
    let mut at: Vec<(f64, [f64; 3])> = faces
        .iter()
        .filter(|f| f.0 & mask != 0 && (f.2[2] > f64::from(mid_z)) == front && f.2[0].abs() > 0.2)
        .map(|f| (f.1, f.2))
        .collect();
    at.sort_by(|a, b| a.1[1].total_cmp(&b.1[1]));
    let mut best = (0.0f64, [0.0f64; 3]);
    for group in at.chunk_by(|a, b| b.1[1] - a.1[1] <= LAMP_GAP_M) {
        let area: f64 = group.iter().map(|g| g.0).sum();
        let pair = group.iter().any(|g| g.1[0] > 0.0) && group.iter().any(|g| g.1[0] < 0.0);
        if (front && pair) || (!front && area > best.0) || best.0 == 0.0 {
            let mut s = [0.0; 3];
            for (a, p) in group {
                s[0] += a * p[0].abs();
                s[1] += a * p[1];
                s[2] += a * p[2];
            }
            best = (area, s.map(|c| c / area));
        }
    }
    (best.0 > 0.0).then(|| best.1.map(|c| c as f32))
}

/// A lamp's place as one of a model's spare words (eo-render agents_lamps.wgsl
/// `lt_lamp_word`; the rear lamps' in wheel 2's w, the headlamps' in wheel 3's):
/// centimetres, x in bits 0-7, y in 8-16, z + 1024 in 17-27, and 1 in bits 28-31,
/// which tells it from a float a wheel's w holds otherwise (0: no lamp).
pub fn lamp_word(p: [f32; 3]) -> f32 {
    let q = |m: f32, max: f32| (m * 100.0).round().clamp(0.0, max) as u32;
    f32::from_bits((1 << 28) | q(p[0], 255.0) | (q(p[1], 511.0) << 8) | (q(p[2] + 10.24, 2047.0) << 17))
}

/// `lamp_word` read back (as the shaders read it; None for none).
pub fn lamp_from_word(w: f32) -> Option<[f32; 3]> {
    let u = w.to_bits();
    (u >> 28 == 1).then(|| [(u & 255) as f32 / 100.0, ((u >> 8) & 511) as f32 / 100.0, ((u >> 17) & 2047) as f32 / 100.0 - 10.24])
}

/// Where a model's low beam leaves (the left one), from its headlamps' word: the
/// lens's centre, held no deeper than 0.2 m behind the body's nose (the shaders'
/// `lt_head_lamp_at` and `ls_headlamps`). None for a model without the word.
pub fn head_lamp_place(m: &crate::GpuModel) -> Option<[f32; 3]> {
    let mut p = lamp_from_word(m.wheel[3][3])?;
    if m.pad[1] != 0 {
        let nose = ((m.pad[1] >> 16) as u16 as i16) as f32 / 1000.0;
        p[2] = p[2].max(nose - 0.2);
    }
    Some(p)
}

/// A painted box over a body's bounds: the last distance level, and the
/// stand-in for a body whose GLBs are missing from the checkout.
pub fn box_body(min: [f32; 3], max: [f32; 3]) -> CookedBody {
    let paint = AgentMaterial { base: [0.8, 0.8, 0.8, 1.0], params: [0.4, 0.0, 0.0, 0.0], layer: -1, flags: M_PAINT, ..Default::default() };
    let glass = AgentMaterial { base: [0.03, 0.033, 0.035, 1.0], params: [0.1, 0.0, 0.0, 0.0], layer: -1, flags: 0, ..Default::default() };
    let tyre = AgentMaterial { base: [0.014, 0.014, 0.015, 1.0], params: [0.9, 0.0, 0.0, 0.0], layer: -1, flags: 0, ..Default::default() };
    let mut b = CookedBody { materials: vec![paint, glass, tyre], material_names: vec!["box-paint".into(), "box-glass".into(), "box-tyre".into()], min, max, ..Default::default() };
    let h = max[1] - min[1];
    let (x0, x1, z0, z1) = (min[0] * 0.98, max[0] * 0.98, min[2], max[2]);
    // Lower body (tyres band), painted body, glasshouse.
    let y_sill = min[1].max(0.0) + h * 0.18;
    let y_belt = min[1].max(0.0) + h * 0.62;
    let mut cuboid = |lo: [f32; 3], hi: [f32; 3], m: u32| {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([1.0, 0.0, 0.0], [[hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [hi[0], hi[1], hi[2]], [hi[0], lo[1], hi[2]]]),
            ([-1.0, 0.0, 0.0], [[lo[0], lo[1], hi[2]], [lo[0], hi[1], hi[2]], [lo[0], hi[1], lo[2]], [lo[0], lo[1], lo[2]]]),
            ([0.0, 1.0, 0.0], [[lo[0], hi[1], lo[2]], [lo[0], hi[1], hi[2]], [hi[0], hi[1], hi[2]], [hi[0], hi[1], lo[2]]]),
            ([0.0, -1.0, 0.0], [[lo[0], lo[1], hi[2]], [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], lo[1], hi[2]]]),
            ([0.0, 0.0, 1.0], [[hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]], [lo[0], lo[1], hi[2]]]),
            ([0.0, 0.0, -1.0], [[lo[0], lo[1], lo[2]], [lo[0], hi[1], lo[2]], [hi[0], hi[1], lo[2]], [hi[0], lo[1], lo[2]]]),
        ];
        for (n, q) in faces {
            let base = b.vertices.len() as u32;
            for p in q {
                b.vertices.push(AgentVertex { pos: p, normal: pack_normal(Vec3::from(n)), tag: tag(m, 0), ..Default::default() });
            }
            b.opaque.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            b.triangles += 2;
        }
    };
    cuboid([x0 * 0.92, min[1].max(0.0), z0 * 0.96], [x1 * 0.92, y_sill, z1 * 0.96], 2);
    cuboid([x0, y_sill, z0], [x1, y_belt, z1], 0);
    let zl = z1 - z0;
    cuboid([x0 * 0.94, y_belt, z0 + zl * 0.2], [x1 * 0.94, max[1], z1 - zl * 0.25], 1);
    b
}

/// The far body's geometric error (`--car-detail`): the simplifier may move
/// the surface by at most this many metres. The far slot starts at 220 m
/// under `--car-detail 1` (260 m under 2), where a metre is about 4.9 px of
/// a 1080 px frame at the game's 52 degree field: 0.2 m is about a pixel
/// there. Over the shipped fleet this keeps 1,080-1,800 of LOD 2's
/// 5,380-6,000 triangles (eo-agents tests/far_body.rs prints each body).
pub const FAR_BODY_ERROR_M: f32 = 0.2;
/// Bump when `far_body` changes what it makes (it is part of the library's cache key).
pub const FAR_BODY_VERSION: u32 = 1;
/// The far body's triangle budget, shared among its material runs by their
/// share of the source's; the error (`FAR_BODY_ERROR_M`) binds first on the
/// shipped fleet, so this only caps a denser body.
pub const FAR_BODY_TRIANGLES: usize = 600;
/// A material run this small is kept whole in the far body (lamp lenses, badges).
pub const FAR_BODY_KEEP_TRIANGLES: usize = 24;

/// A far body made from a finer cooked LOD (the far slot under `--car-detail`,
/// in place of `box_body`): each run of triangles that shares a vertex tag
/// (material and wheel part) is simplified on its own with meshopt, toward
/// its share of `target_triangles` but never past `max_error_m` from the
/// source surface, so paint, glass, lamps and tyres keep their materials and
/// the wheels still spin about their pivots. The vertices are the source's
/// own (the simplifier only picks among them), compacted to the ones still
/// used. Bounds, pivots and the material table are the source's.
/// Deterministic: the same source gives the same body.
pub fn far_body(src: &CookedBody, target_triangles: usize, max_error_m: f32) -> CookedBody {
    // Triangles grouped by their first vertex's tag, in the order the tags first appear.
    let groups = |list: &[u32]| {
        let mut order: Vec<u32> = vec![];
        let mut by_tag: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for t in list.chunks_exact(3) {
            let tag = src.vertices[t[0] as usize].tag;
            by_tag.entry(tag).or_insert_with(|| {
                order.push(tag);
                vec![]
            });
            by_tag.get_mut(&tag).unwrap().extend_from_slice(t);
        }
        order.into_iter().map(|t| by_tag.remove(&t).unwrap()).collect::<Vec<_>>()
    };
    // The bodies are built from panel-cut pieces whose borders an
    // edge-collapse simplifier may not move (it kept ~45 % of LOD 2 even at a
    // 0.3 m error), so each group is clustered instead (meshopt's sloppy
    // simplifier, which ignores topology) down to the error. A group of at
    // most `FAR_BODY_KEEP_TRIANGLES` (a lamp lens, a badge) is kept whole, so
    // the lamps still light at night. The clustering runs over every vertex
    // it is handed, so each group gets a vertex buffer of its own vertices
    // alone (else it would pick another material's vertex), and its error is
    // relative to that buffer's extent.
    let total = ((src.opaque.len() + src.glass.len()) / 3).max(1);
    let simplify = |list: &[u32]| -> Vec<u32> {
        let mut out = vec![];
        for g in groups(list) {
            let n = g.len() / 3;
            // The coupe's coarsest lamp inserts are already reduced. A
            // position-only collapse would destroy their diffuser UVs.
            let mat = (src.vertices[g[0] as usize].tag & 0xffff) as usize;
            if n <= FAR_BODY_KEEP_TRIANGLES || src.materials.get(mat).is_some_and(|m| crate::library::local_coupe::filtered_layer(m.layer)) {
                out.extend_from_slice(&g);
                continue;
            }
            // the group's own vertices (local index -> source index) and its indices into them.
            let mut local: BTreeMap<u32, u32> = BTreeMap::new();
            let mut back: Vec<u32> = vec![];
            let li: Vec<u32> = g
                .iter()
                .map(|&i| {
                    *local.entry(i).or_insert_with(|| {
                        back.push(i);
                        back.len() as u32 - 1
                    })
                })
                .collect();
            let pos: Vec<[f32; 3]> = back.iter().map(|&i| src.vertices[i as usize].pos).collect();
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for p in &pos {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max).max(1e-3);
            let Ok(adapter) = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&pos), std::mem::size_of::<[f32; 3]>(), 0) else {
                out.extend_from_slice(&g);
                continue;
            };
            let want = (n * target_triangles).div_ceil(total).max(FAR_BODY_KEEP_TRIANGLES);
            let s = meshopt::simplify_sloppy(&li, &adapter, want * 3, max_error_m / extent, None);
            if s.is_empty() {
                out.extend_from_slice(&g);
            } else {
                out.extend(s.iter().map(|&l| back[l as usize]));
            }
        }
        out
    };
    let (opaque, glass) = (simplify(&src.opaque), simplify(&src.glass));
    // Keep the vertices still used, in first-use order.
    let mut remap = vec![u32::MAX; src.vertices.len()];
    let mut b = CookedBody { workshop_pigment: src.workshop_pigment, materials: src.materials.clone(), material_names: src.material_names.clone(), extensions: src.extensions.clone(), extension_maps: src.extension_maps.clone(), pivots: src.pivots, min: src.min, max: src.max, ..Default::default() };
    let mut take = |list: &[u32], vertices: &mut Vec<AgentVertex>| -> Vec<u32> {
        list.iter()
            .map(|&i| {
                if remap[i as usize] == u32::MAX {
                    remap[i as usize] = vertices.len() as u32;
                    vertices.push(src.vertices[i as usize]);
                }
                remap[i as usize]
            })
            .collect()
    };
    b.opaque = take(&opaque, &mut b.vertices);
    b.glass = take(&glass, &mut b.vertices);
    b.triangles = ((b.opaque.len() + b.glass.len()) / 3) as u32;
    if b.opaque.is_empty() {
        return box_body(src.min, src.max);
    }
    b
}

#[cfg(test)]
mod reflex_tests {
    use super::*;

    /// The bus's marker reflector is told apart; the lit indicator and its cells are not.
    #[test]
    fn a_reflector_in_a_lamps_slot_is_marked_and_a_lamp_is_not() {
        assert_eq!(reflex_flag("VehicleIndicator | reflector", M_INDICATOR), crate::M_REFLEX);
        for name in ["VehicleIndicator", "VehicleIndicator | lamp cells", "VehicleReverse | door lamp"] {
            assert_eq!(reflex_flag(name, M_INDICATOR), 0, "{name}");
        }
        assert_eq!(reflex_flag("VehicleTaillampLens | reflector", 0), 0, "no lamp, no emission to take away");
    }
}
