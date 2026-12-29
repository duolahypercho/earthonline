//! Optional contact for generated bodies on a surveyed, fixed seat.
//! The chair is in the simulation's seat frame. The skin is sampled in
//! body space, then transformed exactly once into this frame. No actor
//! height, thickness or support offset is supplied by the caller.
use super::{
    BipPose, J_L_CALF, J_L_FOOT, J_L_THIGH, J_L_TOE, J_PELVIS, J_R_CALF, J_R_FOOT,
    J_R_THIGH, J_R_TOE, LIVE_POSE_JOINTS, Library, LivePosePool, TWO_BONE_EXTENSION,
    interaction::{seat_reach, seat_step}, smoothstep, solve_two_bone_ik,
};
use glam::{Mat3, Quat, Vec2, Vec3};
use std::collections::HashMap;

const LEGS: [(usize, usize, usize, usize); 2] = [
    (J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE),
    (J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE),
];
const CELLS: usize = 16;

fn horizontal(point: Vec3) -> Vec2 {
    Vec2::new(point.x, point.z)
}

struct Face {
    a: Vec3,
    ab: Vec3,
    ac: Vec3,
    inv_area: f32,
}

impl Face {
    fn plane_height(&self, p: Vec2) -> f32 {
        let delta = p - horizontal(self.a);
        let u = delta.perp_dot(horizontal(self.ac)) * self.inv_area;
        let v = horizontal(self.ab).perp_dot(delta) * self.inv_area;
        self.a.y + u * self.ab.y + v * self.ac.y
    }

    // Clip the actual skin triangle to the projected pan, keeping Y.
    // This also handles a vertical garment edge and a pan corner inside
    // a garment face with no skin vertices inside the pan.
    fn gap(&self, triangle: [Vec3; 3]) -> Option<f32> {
        let mut polygon = [Vec3::ZERO; 8];
        polygon[..3].copy_from_slice(&triangle);
        let mut count = 3;
        let corners = [self.a, self.a + self.ab, self.a + self.ac];
        for edge in 0..3 {
            let a = horizontal(corners[edge]);
            let axis = horizontal(corners[(edge + 1) % 3]) - a;
            // An upward normal gives clockwise projected XZ winding.
            let distance = |p: Vec3| (horizontal(p) - a).perp_dot(axis);
            let mut clipped = [Vec3::ZERO; 8];
            let mut next = 0;
            let mut from = polygon[count - 1];
            let mut d = distance(from);
            for &to in &polygon[..count] {
                let e = distance(to);
                if (d >= 0.) != (e >= 0.) {
                    clipped[next] = from.lerp(to, d / (d - e));
                    next += 1;
                }
                if e >= 0. {
                    clipped[next] = to;
                    next += 1;
                }
                from = to;
                d = e;
            }
            if next == 0 { return None; }
            polygon = clipped;
            count = next;
        }
        let signed = |p: Vec3| p.y - self.plane_height(horizontal(p));
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for &p in &polygon[..count] {
            let gap = signed(p);
            low = low.min(gap);
            high = high.max(gap);
        }
        // Use the conservative whole-face depth only for a real crossing.
        // A vertex outside the cushion alone cannot trigger support.
        if low <= 0. && high >= 0. {
            low = low.min(triangle.into_iter().map(signed).fold(f32::INFINITY, f32::min));
        }
        Some(low)
    }

    fn height(&self, p: Vec2) -> Option<f32> {
        let delta = p - horizontal(self.a);
        let u = delta.perp_dot(horizontal(self.ac)) * self.inv_area;
        let v = horizontal(self.ab).perp_dot(delta) * self.inv_area;
        (u >= -1e-6 && v >= -1e-6 && u + v <= 1.000001)
            .then_some(self.a.y + u * self.ab.y + v * self.ac.y)
    }
}

/// Upward cushion triangles in metres, local to the seat target, with the
/// positive Z axis pointing along its heading. Supply the actual pan only.
/// The mesh origin can differ from the logical seat point.
#[derive(Clone)]
pub struct ChairPan {
    low: Vec2,
    high: Vec2,
    factor: Vec2,
    faces: std::sync::Arc<[Face]>,
    bins: std::sync::Arc<[Vec<usize>]>,
    structure: Option<std::sync::Arc<[[Vec3; 3]]>>,
    thighs: bool,
}

impl ChairPan {
    pub fn new(top: &[[Vec3; 3]]) -> Option<Self> {
        if top.is_empty() { return None; }
        let mut low = Vec2::splat(f32::INFINITY);
        let mut high = -low;
        let mut faces = Vec::with_capacity(top.len());
        for &[a, b, c] in top {
            let ab = b - a;
            let ac = c - a;
            let normal = ab.cross(ac).try_normalize()?;
            if !a.is_finite() || !b.is_finite() || !c.is_finite() || normal.y <= 0.8 {
                return None;
            }
            low = low.min(horizontal(a.min(b).min(c)));
            high = high.max(horizontal(a.max(b).max(c)));
            faces.push(Face { a, ab, ac, inv_area: horizontal(ab).perp_dot(horizontal(ac)).recip() });
        }
        let factor = Vec2::splat(CELLS as f32) / (high - low);
        if !factor.is_finite() { return None; }
        let mut pan = Self { low, high, factor, faces: faces.into(), bins: vec![Vec::new(); CELLS * CELLS].into(), structure: None, thighs: false };
        for (i, &[a, b, c]) in top.iter().enumerate() {
            let [x0, z0] = pan.cell(horizontal(a.min(b).min(c)));
            let [x1, z1] = pan.cell(horizontal(a.max(b).max(c)));
            for z in z0..=z1 {
                for x in x0..=x1 {
                    std::sync::Arc::get_mut(&mut pan.bins)?[z * CELLS + x].push(i);
                }
            }
        }
        Some(pan)
    }

    /// Explicit opt-in for a fitted seat with a measured side transfer.
    /// Ordinary chairs retain the existing indexed hip-only support.
    pub fn with_thigh_support(mut self) -> Self {
        self.thighs = true;
        self
    }

    /// Original chair faces in the same seat-local coordinates as the pan.
    /// Cloning an admitted seat shares these faces until a shell is replaced.
    pub fn with_backrest(mut self, triangles: &[[Vec3; 3]]) -> Self {
        self.structure = (!triangles.is_empty() && triangles.iter().flatten().all(|p| p.is_finite()))
            .then(|| std::sync::Arc::from(triangles));
        self
    }

    fn cell(&self, p: Vec2) -> [usize; 2] {
        ((p - self.low) * self.factor).to_array().map(|v| (v as usize).min(CELLS - 1))
    }

    fn height(&self, p: Vec2) -> Option<f32> {
        if !p.is_finite() || p.cmplt(self.low).any() || p.cmpgt(self.high).any() {
            return None;
        }
        let [x, z] = self.cell(p);
        self.bins[z * CELLS + x].iter().filter_map(|&i| self.faces[i].height(p)).reduce(f32::max)
    }

    fn triangle_gap(&self, triangle: [Vec3; 3]) -> Option<f32> {
        let [a, b, c] = triangle.map(horizontal);
        let low = a.min(b).min(c);
        let high = a.max(b).max(c);
        if high.cmplt(self.low).any() || low.cmpgt(self.high).any() { return None; }
        let [x0, z0] = self.cell(low);
        let [x1, z1] = self.cell(high);
        let mut gap = None::<f32>;
        for z in z0..=z1 {
            for x in x0..=x1 {
                for &i in &self.bins[z * CELLS + x] {
                    let face = &self.faces[i];
                    // Visit a face once, at the first shared bin.
                    let start = self.cell(horizontal(face.a.min(face.a + face.ab).min(face.a + face.ac)));
                    if x != x0.max(start[0]) || z != z0.max(start[1]) { continue; }
                    if let Some(value) = face.gap(triangle) {
                        gap = Some(gap.map_or(value, |prior| prior.min(value)));
                    }
                }
            }
        }
        gap
    }
}

#[derive(Default)]
pub(super) struct ChairSupport {
    pan: Option<ChairPan>,
    samples: HashMap<u32, Option<Samples>>,
    thighs: HashMap<u32, Option<ThighSamples>>,
    trace: Option<AnchorTrace>,
}

#[derive(Default)]
struct AnchorTrace {
    seated_limit: bool,
    rising_limit: bool,
}

/// Keep the original endpoints and five bisections on the usual path.
/// A clipped hem can leave the pan and re-enter it as the knees turn.
/// If the inner endpoint fails, probe the same strip in 1/8 steps,
/// then refine the first usable interval to the usual 1/32 precision.
fn anchor_fraction(mut trial: impl FnMut(f32) -> bool) -> Option<f32> {
    if trial(0.) { return Some(0.); }
    let (mut low, mut high, steps) = if trial(1.) {
        (0., 1., 5)
    } else {
        let i = (1..8).find(|&i| trial(i as f32 / 8.))?;
        ((i - 1) as f32 / 8., i as f32 / 8., 2)
    };
    for _ in 0..steps {
        let middle = (low + high) * 0.5;
        if trial(middle) { high = middle; } else { low = middle; }
    }
    Some(high)
}

impl LivePosePool {
    /// Enable the measured support only while the corresponding chair is
    /// in use. A caller with a different seat must provide its own pan.
    pub fn set_chair_support(&mut self, pan: Option<ChairPan>) {
        self.chair_support.pan = pan;
    }
}

struct Samples {
    hip: Vec<usize>,
    shoes: [Vec<usize>; 2],
}

// Indexed triangles, including shared garment seams and partially weighted
// thigh vertices. Keep the original mesh's base offset and retain a compact
// scratch buffer so every selected vertex is skinned once per iteration.
struct ThighSamples {
    vertices: Vec<usize>,
    triangles: Vec<[usize; 3]>,
    points: Vec<Vec3>,
}

impl ThighSamples {
    fn from_mesh(lib: &Library, model: u32) -> Option<Self> {
        let mesh = lib.meshes.get(lib.models.get(model as usize)?.meshes[0] as usize)?;
        let first = mesh.first_index as usize;
        let ids = lib.indices.get(first..first.checked_add(mesh.index_count as usize)?)?;
        if ids.is_empty() || ids.len() % 3 != 0 { return None; }
        let max = usize::try_from(*ids.iter().max()?).ok()?;
        let index = |local: usize| usize::try_from(i64::from(mesh.base_vertex) + local as i64).ok();
        if index(max)? >= lib.vertices.len() { return None; }
        let mut lookup = vec![usize::MAX; max + 1];
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for face in ids.chunks_exact(3) {
            let local = [face[0], face[1], face[2]].map(|i| i as usize);
            let indices = [index(local[0])?, index(local[1])?, index(local[2])?];
            let shared = indices.iter().any(|&i| {
                let v = &lib.vertices[i];
                v.joints.into_iter().zip(v.weights).any(|(joint, w)|
                    w != 0 && [J_PELVIS, J_L_THIGH, J_R_THIGH].contains(&usize::from(joint)))
            });
            if !shared { continue; }
            let mut tri = [0; 3];
            for i in 0..3 {
                let slot = &mut lookup[local[i]];
                if *slot == usize::MAX {
                    let v = &lib.vertices[indices[i]];
                    if !Vec3::from(v.pos).is_finite()
                        || v.weights.iter().map(|&w| u16::from(w)).sum::<u16>() != 255
                        || v.joints.into_iter().zip(v.weights)
                            .any(|(j, w)| w != 0 && usize::from(j) >= LIVE_POSE_JOINTS)
                    {
                        return None;
                    }
                    *slot = vertices.len();
                    vertices.push(indices[i]);
                }
                tri[i] = *slot;
            }
            triangles.push(tri);
        }
        let points = vec![Vec3::ZERO; vertices.len()];
        (!triangles.is_empty()).then_some(Self { vertices, triangles, points })
    }

    fn gap(&mut self, skin: &Skin, vertices: &[crate::AgentVertex], pan: &ChairPan) -> Option<f32> {
        for (out, &i) in self.points.iter_mut().zip(&self.vertices) {
            *out = skin.point(&vertices[i]);
        }
        self.triangles.iter().filter_map(|tri| {
            let points = tri.map(|i| self.points[i]);
            pan.triangle_gap(points)
        }).reduce(f32::min)
    }
}

impl Samples {
    fn from_mesh(lib: &Library, model: u32, bind: &[[f32; 3]]) -> Option<Self> {
        let mesh = lib.meshes.get(lib.models.get(model as usize)?.meshes[0] as usize)?;
        let first = mesh.first_index as usize;
        let count = mesh.index_count as usize;
        let ids = lib.indices.get(first..first.checked_add(count)?)?;
        if ids.is_empty() || ids.len() % 3 != 0 { return None; }
        let mut indices = ids.to_vec();
        indices.sort_unstable();
        indices.dedup();
        let mut result = Self { hip: Vec::new(), shoes: [Vec::new(), Vec::new()] };
        let pelvis = bind[J_PELVIS][1];
        for id in indices {
            let index = usize::try_from(i64::from(mesh.base_vertex) + i64::from(id)).ok()?;
            let v = lib.vertices.get(index)?;
            let weight = |joints: &[usize]| -> u16 {
                v.joints.into_iter().zip(v.weights)
                    .filter(|(j, _)| joints.contains(&usize::from(*j)))
                    .map(|(_, w)| u16::from(w)).sum()
            };
            // Match the independent indexed contact probe. This covers the
            // pelvis and upper thigh, including garments, excluding knees.
            let hip = weight(&[J_PELVIS, J_L_THIGH, J_R_THIGH]) >= 128
                && (pelvis - 0.18..=pelvis + 0.04).contains(&v.pos[1]);
            let shoe = LEGS.iter().position(|&(_, _, foot, toe)| weight(&[foot, toe]) >= 128);
            if !hip && shoe.is_none() { continue; }
            if !Vec3::from(v.pos).is_finite()
                || v.weights.iter().map(|&w| u16::from(w)).sum::<u16>() != 255
                || v.joints.into_iter().zip(v.weights)
                    .any(|(j, w)| w != 0 && usize::from(j) >= LIVE_POSE_JOINTS)
            {
                return None;
            }
            if hip { result.hip.push(index); }
            if let Some(side) = shoe { result.shoes[side].push(index); }
        }
        (!result.hip.is_empty() && result.shoes.iter().all(|s| !s.is_empty())).then_some(result)
    }
}

/// The same weighted skin transform as BipPose::write_skin_rows, expressed
/// in the chair frame to avoid loss of precision in distant world regions.
struct Skin {
    rows: [(Mat3, Vec3); LIVE_POSE_JOINTS],
}

impl Skin {
    fn new(pose: &BipPose, bind: &[[f32; 3]], origin: Vec3, rot: Quat, scale: f32) -> Self {
        let rows = std::array::from_fn(|i| {
            let rotation = Mat3::from_quat(rot * pose.dq[i]) * scale;
            let offset = origin + rot * (pose.pos[i] * scale) - rotation * Vec3::from(bind[i]);
            (rotation, offset)
        });
        Self { rows }
    }

    fn point(&self, v: &crate::AgentVertex) -> Vec3 {
        let p = Vec3::from(v.pos);
        let mut result = Vec3::ZERO;
        for (joint, weight) in v.joints.into_iter().zip(v.weights) {
            if weight == 0 { continue; }
            let (rotation, offset) = self.rows[usize::from(joint)];
            result += (rotation * p + offset) * (f32::from(weight) / 255.);
        }
        result
    }

    fn hip_gap(&self, vertices: &[crate::AgentVertex], samples: &Samples, pan: &ChairPan) -> Option<f32> {
        samples.hip.iter().filter_map(|&id| {
            let p = self.point(&vertices[id]);
            pan.height(horizontal(p)).map(|y| p.y - y)
        }).reduce(f32::min)
    }

    fn sole(&self, vertices: &[crate::AgentVertex], ids: &[usize]) -> f32 {
        ids.iter().map(|&id| self.point(&vertices[id]).y).fold(f32::INFINITY, f32::min)
    }
}

impl ChairSupport {
    pub(super) fn backrest(&self) -> Option<&std::sync::Arc<[[Vec3; 3]]>> {
        self.pan.as_ref()?.structure.as_ref()
    }
    pub(super) fn reset(&mut self) {
        self.samples.clear();
        self.thighs.clear();
        self.trace = None;
    }

    /// Pick the outermost usable pair of ankle targets *before* planting.
    /// Test the actual hem at the highest articulated pelvis height for
    /// each candidate. A failed candidate is never used as a planted target.
    pub(super) fn seat_anchors(
        &mut self, lib: &Library, model: u32, bind: &[[f32; 3]], scale: f32,
        chair: Vec3, yaw: f32, stance: Vec3,
    ) -> Option<[Vec3; 2]> {
        // Read once when the interaction first plans its feet. No environment
        // lookup or repeated trial search in the frame-by-frame seat solve.
        let trace = std::env::var("EO_SEAT_ANCHORS").as_deref() == Ok("1");
        self.trace = trace.then(AnchorTrace::default);
        if trace {
            eprintln!("seat_anchors model={model} scale={scale} chair={chair:?} yaw={yaw} stance={stance:?}");
        }
        let pan = self.pan.as_ref().filter(|p| p.thighs)?;
        if !chair.is_finite() || !yaw.is_finite() || !stance.is_finite() { return None; }
        let facing = Quat::from_rotation_y(yaw);
        let mark = facing.inverse() * (stance - chair);
        let (turn, mut feet, inward) = seat_reach::candidates(mark, bind, scale)?;
        let samples = self.samples.entry(model)
            .or_insert_with(|| Samples::from_mesh(lib, model, bind)).as_ref()?;
        let thighs = self.thighs.entry(model)
            .or_insert_with(|| ThighSamples::from_mesh(lib, model)).as_mut()?;
        let mut base = BipPose::bind(bind);
        base.rotate_subtree(J_PELVIS, turn);
        let hips = base.pos[J_PELVIS];
        for p in &mut base.pos { *p -= hips; }
        let skin = |p: &BipPose| Skin::new(p, bind, Vec3::ZERO, Quat::IDENTITY, scale);
        let unposed = skin(&base);
        for (i, (_, _, foot, _)) in LEGS.into_iter().enumerate() {
            let low = unposed.sole(&lib.vertices, &samples.shoes[i]);
            let heel = base.pos[foot].y * scale - low;
            if !heel.is_finite() || heel <= 0. { return None; }
            feet[i].y = mark.y + heel;
        }
        let selected = anchor_fraction(|fraction| {
            let anchors = feet.map(|foot| foot + inward * fraction);
            let mut height = f32::INFINITY;
            for (i, (thigh, calf, foot, _)) in LEGS.into_iter().enumerate() {
                let upper = base.pos[thigh].distance(base.pos[calf]) * scale;
                let lower = base.pos[calf].distance(base.pos[foot]) * scale;
                let reach = seat_reach::articulated_reach(upper, lower);
                let d = anchors[i] - base.pos[thigh] * scale;
                let room = reach * reach - d.with_y(0.).length_squared();
                if !room.is_finite() || room <= 0. {
                    if trace { eprintln!("seat_anchor fraction={fraction} leg={i} no_horizontal_reach"); }
                    return false;
                }
                height = height.min(d.y + room.sqrt());
            }
            if !height.is_finite() || height <= 0. {
                if trace { eprintln!("seat_anchor fraction={fraction} invalid_height={height}"); }
                return false;
            }
            let mut pose = base.clone();
            for p in &mut pose.pos { p.y += height / scale; }
            for (i, (thigh, calf, foot, toe)) in LEGS.into_iter().enumerate() {
                let pole = turn * Vec3::new(if i == 0 { 0.12 } else { -0.12 }, 0.22, 1.);
                solve_two_bone_ik(&mut pose, thigh, calf, foot, anchors[i] / scale, pole);
                pose.rotate_subtree(foot, turn * pose.dq[foot].inverse());
                pose.rotate_subtree(toe, turn * pose.dq[toe].inverse());
            }
            let posed = skin(&pose);
            let gap = thighs.gap(&posed, &lib.vertices, pan);
            if trace {
                eprintln!("seat_anchor fraction={fraction} height_m={height} gap_m={gap:?}");
            }
            // Missing or invalid contact evidence never counts as a fit.
            gap.is_some_and(|g| g.is_finite() && g >= 0.)
        });
        if trace {
            eprintln!("seat_anchors selected={selected:?} original={feet:?} inward={inward:?}");
        }
        let high = selected?;
        Some(feet.map(|foot| chair + facing * (foot + inward * high)))
    }

    /// Run after the native chair pose and before saving the last seated
    /// stance. Supply the active fixed seat only. The two weights are the
    /// native spring and requested transfer phase, respectively.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply(
        &mut self, lib: &Library, model: u32, pose: &mut BipPose, bind: &[[f32; 3]],
        origin: Vec3, rot: Quat, scale: f32, chair: Vec3, yaw: f32,
        weight: f32, requested: f32, floor_y: f32,
    ) {
        let Some(pan) = self.pan.as_ref() else { return };
        if bind.len() != LIVE_POSE_JOINTS || !origin.is_finite() || !chair.is_finite()
            || !rot.is_finite() || !scale.is_finite() || scale <= 0.
            || !yaw.is_finite() || !floor_y.is_finite()
            || !(0.0..=1.).contains(&weight) || !(0.0..=1.).contains(&requested)
            || !pose.pos.iter().all(|p| p.is_finite()) || !pose.dq.iter().all(|q| q.is_finite())
        {
            return;
        }
        let Some(samples) = self.samples.entry(model)
            .or_insert_with(|| Samples::from_mesh(lib, model, bind)).as_ref()
        else { return };
        let mut thighs = if pan.thighs {
            self.thighs.entry(model).or_insert_with(|| ThighSamples::from_mesh(lib, model)).as_mut()
        } else { None };
        let mut measure = |skin: &Skin| {
            let hip = skin.hip_gap(&lib.vertices, samples, pan);
            let thigh = thighs.as_deref_mut().and_then(|s| s.gap(skin, &lib.vertices, pan));
            hip.into_iter().chain(thigh).reduce(f32::min)
        };
        let inv = Quat::from_rotation_y(-yaw);
        let local_origin = inv * (origin - chair);
        let body_to_chair = inv * rot;
        let up = rot.inverse() * Vec3::Y;
        let skin = |p: &BipPose| Skin::new(p, bind, local_origin, body_to_chair, scale);
        let initial = skin(pose);
        let mut feet = LEGS.map(|(_, _, foot, _)| pose.pos[foot]);
        let mut swing = [0.; 2];
        let mut altered = false;
        // Do not pin the toes during a swing. As the requested transition
        // ends, damp the remaining vertical arc before full seat ownership.
        let settle = smoothstep(0.80, 1., requested);
        for (side, target) in feet.iter_mut().enumerate() {
            let gap = initial.sole(&lib.vertices, &samples.shoes[side]) - (floor_y - chair.y);
            if !gap.is_finite() { return; }
            let step = seat_step(side, weight);
            let landing = if requested < weight {
                // A rise can inherit an airborne ankle from the original
                // approach. Finish this step on the floor rather than
                // returning to that old height.
                1. - smoothstep(0., 0.5, step)
            } else {
                0.
            };
            let contact = settle.max(landing);
            // The first upward motion can be smaller than the planted
            // diagnostic's 0.1% threshold. It still permits vertical lift.
            if step < 0.999 && gap > 0. && contact < 1. {
                swing[side] = step;
            }
            let correction = -gap * if gap < 0. { 1. } else { contact };
            if correction.abs() > 0.00001 {
                *target += up * (correction / scale);
                altered = true;
            }
        }
        let Some(mut gap) = measure(&initial) else { return };
        let mut solved = pose.clone();
        if altered {
            plant(&mut solved, feet);
            let Some(next) = measure(&skin(&solved)) else { return };
            gap = next;
        }
        // The occupied pan is a unilateral support on transfer. Once
        // seated, close a positive gap too. Re-sampling accounts for the
        // moving thigh weights after each change in knee angle.
        let aim = gap.max(0.) * (1. - settle);
        for _ in 0..5 {
            if !gap.is_finite() { return; }
            let delta = (aim - gap) / scale;
            if delta.abs() * scale < 0.0001 { break; }
            let lift = reachable_lift(&solved, feet, up, delta, swing);
            if delta > 0. && lift < delta && let Some(trace) = &mut self.trace {
                let rising = requested < weight;
                let first = if rising { &mut trace.rising_limit } else { &mut trace.seated_limit };
                if !*first && weight >= 0.98 {
                    *first = true;
                    eprintln!("seat_lift model={model} chair={chair:?} weight={weight} requested={requested} \
                        gap_m={gap} wanted_m={} allowed_m={} rising={rising}", delta * scale, lift * scale);
                }
            }
            if lift.abs() * scale < 0.00001 { break; }
            for point in &mut solved.pos {
                *point += up * lift;
            }
            shorten_swing(&solved, &mut feet, swing, up);
            plant(&mut solved, feet);
            let Some(next) = measure(&skin(&solved)) else { return };
            gap = next;
            altered = true;
        }
        if altered && solved.pos.iter().all(|p| p.is_finite()) && solved.dq.iter().all(|q| q.is_finite()) {
            *pose = solved;
        }
    }
}

// The admissible pelvis height depends on the actual ankle anchors and
// each leg's current length. Never stretch a leg to reach a cushion.
fn reachable_lift(pose: &BipPose, feet: [Vec3; 2], up: Vec3, delta: f32, swing: [f32; 2]) -> f32 {
    let mut lift = delta;
    for (side, ((thigh, calf, foot, _), target)) in LEGS.into_iter().zip(feet).enumerate() {
        if swing[side] > 0. { continue; }
        let length = pose.pos[thigh].distance(pose.pos[calf]) + pose.pos[calf].distance(pose.pos[foot]);
        let reach = length * TWO_BONE_EXTENSION;
        let offset = pose.pos[thigh] - target;
        let height = offset.dot(up);
        let available = (reach * reach - (offset - up * height).length_squared()).max(0.).sqrt();
        lift = lift.min((available - height).max(0.)).max((-available - height).min(0.));
    }
    lift
}

// During a swing the ankle is free to follow the rising hip. Project only
// an unreachable target onto the reach sphere, preserving the other leg's
// anchor and the shoe orientation.
fn shorten_swing(pose: &BipPose, feet: &mut [Vec3; 2], swing: [f32; 2], up: Vec3) {
    for (side, (thigh, calf, foot, _)) in LEGS.into_iter().enumerate() {
        if swing[side] <= 0. { continue; }
        let reach = (pose.pos[thigh].distance(pose.pos[calf])
            + pose.pos[calf].distance(pose.pos[foot])) * TWO_BONE_EXTENSION;
        let delta = feet[side] - pose.pos[thigh];
        let distance = delta.length();
        if distance <= reach { continue; }
        if swing[side] <= 0.001 {
            // At toe-off maintain the planted horizontal anchor until
            // the normal swing begins. Solve the remaining height exactly.
            let height = -delta.dot(up);
            let planar = delta + up * height;
            let allowed = (reach * reach - planar.length_squared()).max(0.).sqrt();
            feet[side] += up * (height - allowed).max(0.);
        } else {
            feet[side] -= delta * ((distance - reach) / distance);
        }
    }
}

fn plant(pose: &mut BipPose, feet: [Vec3; 2]) {
    for ((thigh, calf, foot, toe), target) in LEGS.into_iter().zip(feet) {
        let pole = pose.pos[calf] - pose.pos[thigh];
        let ankle = pose.dq[foot];
        let toe_rotation = pose.dq[toe];
        solve_two_bone_ik(pose, thigh, calf, foot, target, pole);
        pose.rotate_subtree(foot, ankle * pose.dq[foot].inverse());
        pose.rotate_subtree(toe, toe_rotation * pose.dq[toe].inverse());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentVertex, GpuMesh, GpuModel};

    fn pan() -> ChairPan {
        let a = Vec3::new(-0.22, 0.01, -0.22);
        let b = Vec3::new(-0.22, 0.01, 0.22);
        let c = Vec3::new(0.22, 0.02, 0.22);
        let d = Vec3::new(0.22, 0.02, -0.22);
        ChairPan::new(&[[a, b, c], [a, c, d]]).unwrap()
    }

    #[test]
    fn chair_support_anchor_search_preserves_clear_endpoints_and_bounds_work() {
        let mut trials = Vec::new();
        assert_eq!(anchor_fraction(|x| { trials.push(x); true }), Some(0.));
        assert_eq!(trials, [0.]);
        trials.clear();
        assert_eq!(anchor_fraction(|x| { trials.push(x); x >= 0.31 }), Some(10. / 32.));
        assert_eq!(trials, [0., 1., 0.5, 0.25, 0.375, 0.3125, 0.28125]);
        trials.clear();
        assert_eq!(anchor_fraction(|x| { trials.push(x); false }), None);
        assert_eq!(trials, [0., 1., 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]);
    }

    #[test]
    fn chair_support_anchor_search_recovers_a_clear_middle_after_both_ends_fail() {
        // A first admissible strip ends before the inner mark. A later
        // admissible strip must not take priority over the outer one.
        let clear = |x: f32| (0.29..=0.44).contains(&x) || (0.7..=0.85).contains(&x);
        let mut trials = Vec::new();
        let chosen = anchor_fraction(|x| { trials.push(x); clear(x) }).unwrap();
        assert_eq!(chosen, 10. / 32.);
        assert!(clear(chosen) && !clear(chosen - 1. / 32.));
        assert_eq!(trials, [0., 1., 0.125, 0.25, 0.375, 0.3125, 0.28125]);
        let mut count = 0;
        let last = anchor_fraction(|x| { count += 1; (0.85..0.92).contains(&x) });
        assert_eq!(last, Some(0.875));
        assert_eq!(count, 11);
    }

    #[test]
    fn chair_support_samples_only_the_real_top() {
        let pan = pan();
        assert!((pan.height(Vec2::ZERO).unwrap() - 0.015).abs() < 1e-6);
        assert!((pan.height(Vec2::new(-0.11, 0.11)).unwrap() - 0.0125).abs() < 1e-6);
        assert!(pan.height(Vec2::new(0.221, 0.)).is_none());
        assert!(ChairPan::new(&[[Vec3::ZERO, Vec3::X, Vec3::Z]]).is_none());
        assert!(ChairPan::new(&[[Vec3::ZERO; 3]]).is_none());
    }

    #[test]
    fn chair_support_clips_garment_edges_to_the_actual_pan() {
        let pan = pan().with_thigh_support();
        let crossing = [
            Vec3::new(-0.30, 0.005, 0.),
            Vec3::new(0.30, 0.025, 0.),
            Vec3::new(0., 0.025, 0.35),
        ];
        assert!(crossing.iter().all(|p| pan.height(horizontal(*p)).is_none()));
        let gap = pan.triangle_gap(crossing).unwrap();
        assert!((gap + 0.003182).abs() < 0.00001, "conservative whole triangle gap {gap}");
        assert!(pan.triangle_gap(crossing.map(|p| p + Vec3::X)).is_none());
        let vertical = [Vec3::new(0., 0.010, -0.3), Vec3::new(0., 0.020, 0.3),
            Vec3::new(0., 0.025, 0.3)];
        assert!((pan.triangle_gap(vertical).unwrap() + 0.005).abs() < 0.00001);
    }

    fn rig() -> (Library, [[f32; 3]; LIVE_POSE_JOINTS]) {
        let mut lib = Library::default();
        let mut bind = [[0.; 3]; LIVE_POSE_JOINTS];
        bind[J_PELVIS] = [0., 0.54, 0.];
        let vertex = |joint: usize, pos| AgentVertex {
            pos, joints: [joint as u8, 0, 0, 0], weights: [255, 0, 0, 0], ..Default::default()
        };
        // The first vertex is deliberately unreferenced. An unindexed
        // lower bound would report penetration where no surface exists.
        lib.vertices.push(vertex(J_PELVIS, [0., 0.36, 0.]));
        lib.vertices.push(vertex(J_PELVIS, [0., 0.42, 0.]));
        for (side, (thigh, calf, foot, toe)) in LEGS.into_iter().enumerate() {
            let x = if side == 0 { -0.09 } else { 0.09 };
            bind[thigh] = [x, 0.53, 0.];
            bind[calf] = [x, 0.47, 0.35];
            bind[foot] = [x, 0.095, 0.40];
            bind[toe] = [x, 0.04, 0.54];
            lib.vertices.push(vertex(foot, [x, 0.025, 0.39]));
            lib.vertices.push(vertex(toe, [x, 0.025, 0.54]));
        }
        lib.models.push(GpuModel::default());
        lib.meshes.push(GpuMesh { base_vertex: 1, index_count: 6, ..Default::default() });
        lib.indices = vec![0, 1, 2, 0, 3, 4];
        (lib, bind)
    }

    #[test]
    fn chair_support_plans_for_weighted_clothing_before_the_feet_plant() {
        let (mut lib, mut bind) = rig();
        bind[J_PELVIS] = [0., 0.92, 0.];
        lib.vertices.truncate(1);
        let vertex = |joint: usize, pos| AgentVertex {
            pos, joints: [joint as u8, 0, 0, 0], weights: [255, 0, 0, 0], ..Default::default()
        };
        for pos in [[0., 0.80, 0.], [0.01, 0.80, 0.], [0., 0.80, 0.01]] {
            lib.vertices.push(vertex(J_PELVIS, pos));
        }
        for (side, (thigh, calf, foot, _)) in LEGS.into_iter().enumerate() {
            let x = if side == 0 { 0.092 } else { -0.092 };
            bind[thigh] = [x, 0.90, 0.];
            bind[calf] = [x, 0.50, 0.];
            bind[foot] = [x, 0.093, 0.];
            for pos in [[x, 0., 0.], [x + 0.02, 0., 0.], [x, 0., 0.02]] {
                lib.vertices.push(vertex(foot, pos));
            }
        }
        for pos in [[-0.16, 0.71, -0.04], [-0.155, 0.72, -0.04], [-0.16, 0.72, -0.03]] {
            lib.vertices.push(vertex(J_R_THIGH, pos));
        }
        lib.indices = (0..12).collect();
        lib.meshes[0].index_count = 12;
        let chair = Vec3::new(20., 0.46, -1.);
        let yaw = 0.71;
        let facing = Quat::from_rotation_y(yaw);
        let mark = Vec3::new(0.548, -0.46, 0.14);
        let stance = chair + facing * mark;
        let scale = 0.909;
        let mut support = ChairSupport { pan: Some(pan()), ..Default::default() };
        assert!(support.seat_anchors(&lib, 0, &bind, scale, chair, yaw, stance).is_none());
        support.pan = Some(pan().with_thigh_support());
        let anchors = support.seat_anchors(&lib, 0, &bind, scale, chair, yaw, stance).unwrap();
        let (_, initial, inward) = seat_reach::candidates(mark, &bind, scale).unwrap();
        for (p, start) in anchors.into_iter().zip(initial) {
            let local = facing.inverse() * (p - chair);
            assert!((local.y - start.y).abs() < 1e-6);
            assert!((local.z - start.z).abs() < 1e-6);
            assert!(local.x < start.x && local.x >= start.x + inward.x - 1e-6);
        }
        let again = support.seat_anchors(&lib, 0, &bind, scale, chair, yaw, stance).unwrap();
        assert_eq!(anchors, again);
    }

    #[test]
    fn chair_support_thighs_are_opt_in_and_follow_indexed_clothing() {
        let (mut lib, bind) = rig();
        // The point-only rig shares a hip index with each shoe to keep all
        // probes referenced. Those triangles span the entire leg. Build
        // separate local surfaces before measuring interpolated contacts.
        let mut hip = lib.vertices[1];
        for x in [-0.02, 0.02] {
            hip.pos = [x, 0.42, 0.02];
            lib.vertices.push(hip);
        }
        for i in [2, 4] {
            let mut shoe = lib.vertices[i];
            shoe.pos[0] += 0.02;
            lib.vertices.push(shoe);
        }
        lib.indices = vec![0, 5, 6, 1, 2, 7, 3, 4, 8];
        let mut garment = lib.vertices[1];
        // This short hem hangs from the hip, rather than being tethered
        // to a distant shin. Its lower edge is below the old bind band.
        garment.joints = [J_R_THIGH as u8, J_PELVIS as u8, 0, 0];
        garment.weights = [64, 191, 0, 0];
        for pos in [[0., 0.35, 0.], [0.02, 0.355, 0.], [0., 0.355, 0.02]] {
            garment.pos = pos;
            lib.vertices.push(garment);
        }
        lib.indices.extend([9, 10, 11]);
        lib.meshes[0].index_count = lib.indices.len() as u32;
        let mut samples = ThighSamples::from_mesh(&lib, 0).unwrap();
        assert!(samples.vertices.contains(&10) && !samples.vertices.contains(&0));
        assert!(samples.vertices.iter().all(|i| ![2, 3, 4, 5, 8, 9].contains(i)));
        let pose = BipPose::bind(&bind);
        let skin = Skin::new(&pose, &bind, -Vec3::Y * 0.34, Quat::IDENTITY, 1.);
        let before = samples.gap(&skin, &lib.vertices, &pan()).unwrap();
        assert!((before + 0.005).abs() < 0.00001, "initial garment gap {before}");
        let mut support = ChairSupport { pan: Some(pan()), ..Default::default() };
        let chair = Vec3::Y * 0.45;
        let mut ordinary = pose.clone();
        support.apply(&lib, 0, &mut ordinary, &bind, Vec3::ZERO, Quat::IDENTITY,
            1., chair, 0., 1., 1., 0.);
        assert!(support.thighs.is_empty());
        assert_eq!(support.samples[&0].as_ref().unwrap().hip, vec![1, 6, 7]);
        support.pan = Some(pan().with_thigh_support());
        let mut fitted = pose;
        support.apply(&lib, 0, &mut fitted, &bind, Vec3::ZERO, Quat::IDENTITY,
            1., chair, 0., 1., 1., 0.);
        assert!(fitted.pos[J_PELVIS].y > ordinary.pos[J_PELVIS].y);
        let after = Skin::new(&fitted, &bind, -chair, Quat::IDENTITY, 1.);
        let gap = samples.gap(&after, &lib.vertices, support.pan.as_ref().unwrap()).unwrap();
        assert!(gap.abs() < 0.0005, "garment gap {gap}");
        for (_, _, foot, _) in LEGS {
            assert!(fitted.pos[foot].distance(ordinary.pos[foot]) < 0.0001);
        }
    }

    #[test]
    fn chair_support_measures_skin_and_keeps_both_ankle_frames() {
        let (lib, bind) = rig();
        let mut support = ChairSupport::default();
        let origin = Vec3::new(34., 2., -7.);
        for (scale, yaw) in [(0.87, 0.3), (1., 0.), (1.2, -2.2)] {
            let mut pose = BipPose::bind(&bind);
            let rot = Quat::from_rotation_y(yaw);
            let chair = origin + Vec3::Y * (0.45 * scale);
            let before = pose.clone();
            support.apply(&lib, 0, &mut pose, &bind, origin, rot, scale, chair, yaw, 1., 1., origin.y);
            assert_eq!(pose.pos, before.pos);
            support.pan = Some(pan());
            support.apply(&lib, 0, &mut pose, &bind, origin, rot, scale, chair, yaw, 1., 1., origin.y);
            let samples = support.samples[&0].as_ref().unwrap();
            let skin = Skin::new(&pose, &bind, origin - chair, Quat::IDENTITY, scale);
            let gap = skin.hip_gap(&lib.vertices, samples, support.pan.as_ref().unwrap()).unwrap();
            assert!(gap.abs() < 0.0002, "hip gap {gap}");
            for (side, (thigh, calf, foot, toe)) in LEGS.into_iter().enumerate() {
                let height = skin.sole(&lib.vertices, &samples.shoes[side]) + chair.y - origin.y;
                assert!(height.abs() < 0.0002, "sole gap {height}");
                assert!(pose.pos[foot].with_y(0.).distance(before.pos[foot].with_y(0.)) < 0.0001);
                assert!(pose.dq[foot].dot(before.dq[foot]).abs() > 0.99999);
                assert!(pose.dq[toe].dot(before.dq[toe]).abs() > 0.99999);
                for (a, b) in [(thigh, calf), (calf, foot)] {
                    assert!((pose.pos[a].distance(pose.pos[b])
                        - before.pos[a].distance(before.pos[b])).abs() < 0.0001);
                }
            }
            support.pan = None;
        }
    }

    #[test]
    fn chair_support_keeps_a_swing_and_skips_unregistered_surfaces() {
        let (lib, bind) = rig();
        let mut support = ChairSupport { pan: Some(pan()), ..Default::default() };
        let mut pose = BipPose::bind(&bind);
        let old = pose.clone();
        support.apply(&lib, 0, &mut pose, &bind, Vec3::ZERO, Quat::IDENTITY, 1.,
            Vec3::new(1., 0.45, 0.), 0., 1., 1., 0.);
        assert_eq!(pose.pos, old.pos);
        support.apply(&lib, 0, &mut pose, &bind, Vec3::ZERO, Quat::IDENTITY, 1.,
            Vec3::Y * 0.45, 0., 0.6, 0.6, 0.);
        assert!(pose.pos[J_PELVIS].y > old.pos[J_PELVIS].y);
        assert!(pose.pos[J_R_FOOT].distance(old.pos[J_R_FOOT]) < 0.0001);
    }

    #[test]
    fn chair_support_releases_only_the_airborne_leg_at_full_extension() {
        let (lib, bind) = rig();
        let mut support = ChairSupport { pan: Some(pan()), ..Default::default() };
        let mut pose = BipPose::bind(&bind);
        let reach = (pose.pos[J_R_THIGH].distance(pose.pos[J_R_CALF])
            + pose.pos[J_R_CALF].distance(pose.pos[J_R_FOOT])) * TWO_BONE_EXTENSION;
        let target = pose.pos[J_R_THIGH] + Vec3::new(0., -0.43, 0.58).normalize() * reach;
        plant(&mut pose, [Vec3::from(bind[J_L_FOOT]), target]);
        let old = pose.clone();
        let chair = Vec3::Y * 0.45;
        support.apply(&lib, 0, &mut pose, &bind, Vec3::ZERO, Quat::IDENTITY, 1.,
            chair, 0., 0.62, 0.7, 0.);
        let skin = Skin::new(&pose, &bind, -chair, Quat::IDENTITY, 1.);
        let gap = skin.hip_gap(&lib.vertices, support.samples[&0].as_ref().unwrap(),
            support.pan.as_ref().unwrap()).unwrap();
        assert!(gap.abs() < 0.0002, "hip gap {gap}");
        assert!(pose.pos[J_L_FOOT].distance(old.pos[J_L_FOOT]) < 0.0001);
        assert!(pose.pos[J_R_FOOT].y > old.pos[J_R_FOOT].y);
        assert!(pose.pos[J_R_FOOT].z < old.pos[J_R_FOOT].z);
        assert!((pose.pos[J_R_FOOT].distance(pose.pos[J_R_THIGH]) - reach).abs() < 0.0001);
    }

    #[test]
    fn chair_support_toe_off_keeps_horizontal_anchor_without_pinning_the_hip() {
        let (lib, bind) = rig();
        let mut support = ChairSupport { pan: Some(pan()), ..Default::default() };
        let mut pose = BipPose::bind(&bind);
        let reach = (pose.pos[J_R_THIGH].distance(pose.pos[J_R_CALF])
            + pose.pos[J_R_CALF].distance(pose.pos[J_R_FOOT])) * TWO_BONE_EXTENSION;
        let height = pose.pos[J_R_THIGH].y - 0.07024;
        let target = pose.pos[J_R_THIGH] + Vec3::new(0., -height, (reach * reach - height * height).sqrt());
        plant(&mut pose, [Vec3::from(bind[J_L_FOOT]), target]);
        let before = pose.clone();
        let chair = Vec3::Y * 0.45;
        let weight = 0.486;
        assert!((0.0..=0.001).contains(&seat_step(1, weight)) && seat_step(1, weight) > 0.);
        support.apply(&lib, 0, &mut pose, &bind, Vec3::ZERO, Quat::IDENTITY, 1.,
            chair, 0., weight, 0.64, 0.);
        let skin = Skin::new(&pose, &bind, -chair, Quat::IDENTITY, 1.);
        let samples = support.samples[&0].as_ref().unwrap();
        let gap = skin.hip_gap(&lib.vertices, samples, support.pan.as_ref().unwrap()).unwrap();
        assert!(gap.abs() < 0.0002, "hip gap {gap}");
        assert!(pose.pos[J_L_FOOT].distance(before.pos[J_L_FOOT]) < 0.0001);
        assert!(pose.pos[J_R_FOOT].y > before.pos[J_R_FOOT].y);
        assert!(pose.pos[J_R_FOOT].with_y(0.).distance(before.pos[J_R_FOOT].with_y(0.)) < 0.0001);
        let planted = reachable_lift(&before, LEGS.map(|(_, _, foot, _)| before.pos[foot]),
            Vec3::Y, 0.045, [0.; 2]);
        assert!(planted < 0.0001);
    }

    #[test]
    fn chair_support_grounded_exit_does_not_restore_an_airborne_entry() {
        let (lib, bind) = rig();
        let mut support = ChairSupport { pan: Some(pan()), ..Default::default() };
        let mut pose = BipPose::bind(&bind);
        for (side, (_, _, foot, _)) in LEGS.into_iter().enumerate() {
            let lift = if side == 0 { 0.04 } else { 0.06 };
            for i in [foot, foot + 1] { pose.pos[i].y += lift; }
        }
        let chair = Vec3::Y * 0.45;
        support.apply(&lib, 0, &mut pose, &bind, Vec3::ZERO, Quat::IDENTITY, 1.,
            chair, 0., 0.01, 0., 0.);
        let skin = Skin::new(&pose, &bind, -chair, Quat::IDENTITY, 1.);
        let samples = support.samples[&0].as_ref().unwrap();
        for ids in &samples.shoes {
            assert!((skin.sole(&lib.vertices, ids) + chair.y).abs() < 0.0002);
        }
    }
}
