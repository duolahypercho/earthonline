//! Seated hand support and conversational beats. Only an empty-handed
//! actor at a measured table can use the final contact correction.
use super::{
    BipPose, J_L_CALF, J_L_FARM, J_L_HAND, J_L_THIGH, J_L_UARM, J_R_CALF,
    J_R_FARM, J_R_HAND, J_R_THIGH, J_R_UARM, JOINT_PARENT, LIVE_POSE_JOINTS, Library,
    LiveHeroRequest, apply_grip_fingers, orient_hand_frame, smoothstep, solve_two_bone_ik,
};
use crate::{AgentVertex, GpuMesh};
use eo_sim::interaction::TableTarget;
use eo_sim::output::{HeldPropKind, NpcActionCue, NpcActivityHint, NpcReactionKind, SocialState};
use glam::{Quat, Vec3};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct LapReport {
    pub citizen: u32,
    pub model: u32,
    pub right: bool,
    pub weight: f32,
    /// During release the palm can leave the measured footprint. In that
    /// case the gap is the nearest sampled cloth distance, never support.
    pub palm_over_cloth: bool,
    pub palm_gap_m: f32,
    pub finger_gap_m: Option<f32>,
    pub table_clearance_m: f32,
    pub wrist_speed_m_s: Option<f32>,
    pub correction_m: f32,
    /// Fraction of the single-hand speech stroke actually applied.
    pub gesture: f32,
    /// Requested stroke before material and table clearance checks.
    pub requested_gesture: f32,
    /// Separation of the lowest finger and palm samples in the thigh plane.
    pub pad_span_m: f32,
    pub longitudinal_span_m: f32,
}

#[derive(Default)]
pub(super) struct Support {
    source: usize,
    models: HashMap<u32, [Surface; 2]>,
    pub(super) reports: Vec<LapReport>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct State {
    identity: Option<(u32, u32)>,
    age: f32,
    wrists: [Option<Vec3>; 2],
    rest: [Option<Box<Rest>>; 2],
    speech: Speech,
}

const ARMS: [(usize, usize, usize, usize, usize); 2] = [
    (J_L_UARM, J_L_FARM, J_L_HAND, J_L_THIGH, J_L_CALF),
    (J_R_UARM, J_R_FARM, J_R_HAND, J_R_THIGH, J_R_CALF),
];

// Keep the last measured rest relative to the thigh. The base animation
// can move either hand while speaking, but this point follows the cloth
// even as the chair, upper body and camera move independently.
#[derive(Clone, Debug)]
struct Rest {
    wrist: Vec3,
    palm: Quat,
    fingers: [Quat; 15],
}

impl Rest {
    fn capture(pose: &BipPose, side: usize) -> Self {
        let (_, _, wrist, hip, _) = ARMS[side];
        let inverse = pose.dq[hip].inverse();
        Self {
            wrist: inverse * (pose.pos[wrist] - pose.pos[hip]),
            palm: inverse * pose.dq[wrist],
            fingers: std::array::from_fn(|i| {
                let j = wrist + 1 + i;
                pose.dq[JOINT_PARENT[j].unwrap()].inverse() * pose.dq[j]
            }),
        }
    }

    fn place(&self, pose: &mut BipPose, bind: &[[f32; 3]], side: usize) {
        let (shoulder, elbow, wrist, hip, _) = ARMS[side];
        let target = pose.pos[hip] + pose.dq[hip] * self.wrist;
        let out = if side == 0 { 1. } else { -1. };
        let pole = Vec3::new(0.55 * out, -0.6, -0.55);
        solve_two_bone_ik(pose, shoulder, elbow, wrist, target, pole);
        pose.dq[wrist] = (pose.dq[hip] * self.palm).normalize();
        for (i, &rotation) in self.fingers.iter().enumerate() {
            let j = wrist + 1 + i;
            let parent = JOINT_PARENT[j].unwrap();
            let offset = Vec3::from(bind[j]) - Vec3::from(bind[parent]);
            pose.pos[j] = pose.pos[parent] + pose.dq[parent] * offset;
            pose.dq[j] = (pose.dq[parent] * rotation).normalize();
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Stroke {
    side: usize,
    amount: f32,
    phase: f32,
    lowering: bool,
}

#[derive(Clone, Debug, Default)]
struct Speech {
    stroke: Option<Stroke>,
    cooldown: f32,
    // Let the base motion settle before relinquishing the support after
    // a cut, even if the partner has already left the conversation.
    tail: f32,
}

impl Speech {
    fn advance(
        &mut self, req: &LiveHeroRequest<'_>, table: Table, dt: f32, speaking: bool,
    ) -> Option<(usize, f32)> {
        let rich = req.rich.unwrap();
        let cue = rich.behavior;
        let partner = Vec3::from(cue.conversation_partner_pos.map(|p| p as f32));
        let ray = table.rot.inverse() * (partner - table.origin);
        let directed = ray.is_finite() && (0.35..=3.5).contains(&ray.x.hypot(ray.z))
            && ray.z > 0. && ray.y.abs() < 2.5;
        let talking = directed && (cue.is_speaking || speaking);
        self.tail = if talking { 0.65 } else { (self.tail - dt).max(0.) };
        self.cooldown = (self.cooldown - dt).max(0.);
        let beat = if cue.is_speaking { cue.speaking_emphasis.clamp(0., 1.) } else { 0.34 };
        if talking && beat > 0.20 && self.cooldown == 0. && self.stroke.is_none() {
            let (amp, cadence) = crate::npc_live_motion::conversational_gesture_profile(
                req.citizen_key, rich.interaction.map(|p| p.sociability), rich.arousal,
            );
            // Face a partner to one side with the nearer hand. For a
            // reply straight across the table, keep the resident's side.
            let side = if ray.x.abs() > 0.2 {
                usize::from(ray.x < 0.)
            } else {
                (req.citizen_key.wrapping_mul(0x9e3779b97f4a7c15) >> 63) as usize
            };
            self.stroke = Some(Stroke {
                side, amount: amp * (0.62 + 0.38 * beat), phase: 0., lowering: false,
            });
            self.cooldown = 1.8 / cadence;
        }
        let stroke = self.stroke.as_mut()?;
        stroke.lowering |= !talking || stroke.phase >= 1.;
        if stroke.lowering {
            stroke.phase = (stroke.phase - dt / 0.42).max(0.);
            if stroke.phase == 0. {
                self.stroke = None;
                return None;
            }
        } else {
            stroke.phase = (stroke.phase + dt / 0.35).min(1.);
        }
        Some((stroke.side, stroke.amount * smoothstep(0., 1., stroke.phase)))
    }
}

// A small fixed set of representative points, sampled once per model.
// Keep the actual vertex weights so jacket, trousers and fingers follow
// their different joints. The bins only select points, never invent skin.
const COLS: usize = 9;
const ROWS: usize = 18;
const N: usize = COLS * ROWS;
const CELL: f32 = 0.024;

#[derive(Default)]
struct Surface {
    thigh: Vec<AgentVertex>,
    hand: Vec<(AgentVertex, bool)>,
}

fn skin(v: &AgentVertex, pose: &BipPose, bind: &[[f32; 3]]) -> Vec3 {
    let p = Vec3::from(v.pos);
    let mut result = Vec3::ZERO;
    for (j, w) in v.joints.into_iter().zip(v.weights) {
        if w == 0 { continue; }
        let j = j as usize;
        result += (pose.pos[j] + pose.dq[j] * (p - Vec3::from(bind[j]))) * (f32::from(w) / 255.);
    }
    result
}

fn cell(x: f32, z: f32) -> Option<usize> {
    let col = (x / CELL + 0.5 * COLS as f32).floor() as usize;
    let row = (z / CELL).floor() as usize;
    (x.abs() < 0.5 * COLS as f32 * CELL && z >= 0. && col < COLS && row < ROWS)
        .then_some(row * COLS + col)
}

fn measure(lib: &Library, mesh: &GpuMesh, bind: &[[f32; 3]]) -> [Surface; 2] {
    let mut ids = Vec::new();
    let start = mesh.first_index as usize;
    let end = start + mesh.index_count as usize;
    if let Some(indices) = lib.indices.get(start..end) {
        ids.extend(indices.iter().filter_map(|&i| {
            let id = usize::try_from(i64::from(mesh.base_vertex) + i64::from(i)).ok()?;
            let v = lib.vertices.get(id)?;
            (v.joints.iter().all(|&j| (j as usize) < LIVE_POSE_JOINTS)
                && v.weights.iter().map(|&w| u16::from(w)).sum::<u16>() == 255
                && Vec3::from(v.pos).is_finite()).then_some(id)
        }));
    }
    ids.sort_unstable();
    ids.dedup();
    std::array::from_fn(|i| {
        let (_, _, wrist, hip, knee) = ARMS[i];
        let origin = Vec3::from(bind[hip]);
        let leg = Vec3::from(bind[knee]) - origin;
        let along = leg.normalize_or_zero();
        let up = along.cross(Vec3::X).normalize_or_zero();
        let hand = Vec3::from(bind[wrist]);
        let fingers = (Vec3::from(bind[wrist + 7]) - hand).normalize_or_zero();
        let lateral = Vec3::from(bind[wrist + 4]) - Vec3::from(bind[wrist + 13]);
        let palm = (lateral.cross(fingers) * if i == 0 { -1. } else { 1. }).normalize_or_zero();
        let across = fingers.cross(palm);
        let mut cloth = [None; N];
        let mut pads = [None; N];
        for &id in &ids {
            let v = lib.vertices[id];
            let p = Vec3::from(v.pos);
            let mut thigh = 0u16;
            let mut hand_weight = 0u16;
            let mut finger_weight = 0u16;
            for (j, w) in v.joints.into_iter().zip(v.weights) {
                let j = j as usize;
                if j == hip { thigh += u16::from(w); }
                if (wrist..=wrist + 15).contains(&j) { hand_weight += u16::from(w); }
                if (wrist + 1..=wrist + 15).contains(&j) { finger_weight += u16::from(w); }
            }
            if thigh >= 128 {
                let d = p - origin;
                let z = d.dot(along);
                if z > 0.15 * leg.length() && z < leg.length() && d.dot(up) > 0.
                    && let Some(k) = cell(d.x, z)
                    && cloth[k].is_none_or(|(h, _)| d.dot(up) > h)
                {
                    cloth[k] = Some((d.dot(up), v));
                }
            }
            if hand_weight >= 128 {
                let d = p - hand;
                let z = d.dot(fingers);
                if z >= 0.012 && let Some(k) = cell(d.dot(across), z * 2.)
                    && pads[k].is_none_or(|(h, _, _)| d.dot(palm) > h)
                {
                    pads[k] = Some((d.dot(palm), v, finger_weight >= 128));
                }
            }
        }
        Surface {
            thigh: cloth.into_iter().flatten().map(|(_, v)| v).collect(),
            hand: pads.into_iter().flatten().map(|(_, v, finger)| (v, finger)).collect(),
        }
    })
}

struct Thigh {
    origin: Vec3,
    along: Vec3,
    lateral: Vec3,
    normal: Vec3,
    cloth: [Option<Vec3>; N],
}

impl Thigh {
    fn new(surface: &Surface, pose: &BipPose, bind: &[[f32; 3]], i: usize) -> Option<Self> {
        let (_, _, _, hip, knee) = ARMS[i];
        let origin = pose.pos[hip];
        let along = (pose.pos[knee] - origin).try_normalize()?;
        let normal = along.cross(pose.dq[hip] * Vec3::X).try_normalize()?;
        let lateral = normal.cross(along);
        let mut thigh = Self { origin, along, lateral, normal, cloth: [None; N] };
        for v in &surface.thigh {
            let p = skin(v, pose, bind) - origin;
            let pos = Vec3::new(p.dot(lateral), p.dot(normal), p.dot(along));
            if let Some(k) = cell(pos.x, pos.z)
                && thigh.cloth[k].is_none_or(|old| old.y < pos.y)
            {
                thigh.cloth[k] = Some(pos);
            }
        }
        Some(thigh)
    }

    // Use the local surface under each pad, not the highest point of a
    // trouser fold somewhere else on the leg. Reject unsupported overhang.
    fn gap(&self, p: Vec3) -> Option<f32> {
        let d = p - self.origin;
        let (x, z) = (d.dot(self.lateral), d.dot(self.along));
        let k = cell(x, z)?;
        let mut height = 0.;
        let mut sum = 0.;
        for row in (k / COLS).saturating_sub(1)..=(k / COLS + 1).min(ROWS - 1) {
            for col in (k % COLS).saturating_sub(1)..=(k % COLS + 1).min(COLS - 1) {
                if let Some(q) = self.cloth[row * COLS + col] {
                    let r2 = (x - q.x).powi(2) + (z - q.z).powi(2);
                    let w = (1. - r2 / (CELL * CELL)).max(0.);
                    height += q.y * w;
                    sum += w;
                }
            }
        }
        (sum > 0.05).then(|| d.dot(self.normal) - height / sum)
    }
}

#[derive(Clone, Copy)]
struct Table {
    origin: Vec3,
    rot: Quat,
    scale: f32,
    center: Vec3,
    radius: f32,
    low: f32,
    high: f32,
}

impl Table {
    fn new(req: &LiveHeroRequest<'_>, table: TableTarget) -> Option<Self> {
        let a = req.agent;
        let center = super::interaction::world_point(req.region_origin, table.center);
        let rot = Quat::from_array(a.rot);
        if !table.valid() || !center.is_finite() || !rot.is_finite() || rot.length_squared() < 0.9
            || !a.scale.is_finite() || a.scale <= 0. || !Vec3::from(a.pos).is_finite()
        {
            return None;
        }
        Some(Self {
            origin: Vec3::from(a.pos), rot: rot.normalize(), scale: a.scale, center,
            radius: table.radius, low: table.underside, high: table.top,
        })
    }

    fn clearance(&self, point: Vec3) -> f32 {
        let p = self.origin + self.rot * (point * self.scale);
        let side = (p.x - self.center.x).hypot(p.z - self.center.z) - self.radius;
        let vertical = (self.low - p.y).max(p.y - self.high);
        side.max(0.).hypot(vertical.max(0.)) + side.max(vertical).min(0.)
    }
}

#[derive(Clone, Copy)]
struct Gaps {
    projected: bool,
    palm: f32,
    fingers: Option<f32>,
    lowest_point: Vec3,
    // Keep the full separation. A thumb or an oblique hand can be
    // beside the palm rather than farther along the thigh.
    separation: Vec3,
    longitudinal: f32,
    table: f32,
}

impl Gaps {
    fn lowest(self) -> f32 {
        self.palm.min(self.fingers.unwrap_or(self.palm))
    }
}

fn gaps(
    surface: &Surface, thigh: &Thigh, table: Table, pose: &BipPose,
    bind: &[[f32; 3]], i: usize,
) -> Option<Gaps> {
    measure_clearance(surface, thigh, table, pose, bind, i, false)
}

fn measure_clearance(
    surface: &Surface, thigh: &Thigh, table: Table, pose: &BipPose,
    bind: &[[f32; 3]], i: usize, release: bool,
) -> Option<Gaps> {
    let (_, elbow, wrist, _, _) = ARMS[i];
    let mut palm = f32::INFINITY;
    let mut fingers = f32::INFINITY;
    let mut palm_point = Vec3::ZERO;
    let mut finger_point = Vec3::ZERO;
    let mut clearance = f32::INFINITY;
    for &(ref v, finger) in &surface.hand {
        let p = skin(v, pose, bind);
        clearance = clearance.min(table.clearance(p));
        if let Some(gap) = thigh.gap(p) {
            if finger && gap < fingers {
                fingers = gap;
                finger_point = p;
            } else if !finger && gap < palm {
                palm = gap;
                palm_point = p;
            }
        }
    }
    // Also clear the sleeve and the wrist joint, including the space
    // between them. The table is a slab, not an infinite vertical wall.
    for k in 0..=8 {
        let p = pose.pos[elbow].lerp(pose.pos[wrist], k as f32 / 8.);
        clearance = clearance.min(table.clearance(p) - 0.042 * table.scale);
    }
    let projected = palm.is_finite();
    if release && !projected {
        // The hand can pass the edge of the leg between two adjacent
        // solves. Keep the IK arc and the slab check alive. This distance
        // is unsigned and is never eligible to acquire support.
        for (v, _) in surface.hand.iter().filter(|(_, finger)| !*finger) {
            let p = skin(v, pose, bind);
            let d = p - thigh.origin;
            let local = Vec3::new(d.dot(thigh.lateral), d.dot(thigh.normal), d.dot(thigh.along));
            for q in thigh.cloth.iter().flatten() {
                let d = local.distance(*q);
                if d < palm {
                    palm = d;
                    palm_point = p;
                }
            }
        }
    }
    let separation = if fingers.is_finite() { finger_point - palm_point } else { Vec3::ZERO };
    (palm.is_finite() && clearance.is_finite()).then_some(Gaps {
        projected, palm, fingers: fingers.is_finite().then_some(fingers),
        lowest_point: if fingers < palm { finger_point } else { palm_point },
        separation: separation - thigh.normal * separation.dot(thigh.normal),
        longitudinal: separation.dot(thigh.along), table: clearance,
    })
}

fn arm_snapshot(pose: &BipPose, side: usize) -> [(Vec3, Quat); 18] {
    let shoulder = ARMS[side].0;
    std::array::from_fn(|k| (pose.pos[shoulder + k], pose.dq[shoulder + k]))
}

fn restore_arm(pose: &mut BipPose, side: usize, arm: [(Vec3, Quat); 18]) {
    let shoulder = ARMS[side].0;
    for (k, (p, q)) in arm.into_iter().enumerate() {
        pose.pos[shoulder + k] = p;
        pose.dq[shoulder + k] = q;
    }
}

// A camera can first admit the resident halfway through a phrase. Seed the
// same neutral lap pose as the chair solver before measuring the pads.
fn neutral(pose: &mut BipPose, bind: &[[f32; 3]], side: usize, sociability: f32) {
    let (shoulder, elbow, wrist, hip, knee) = ARMS[side];
    let leg = pose.pos[knee] - pose.pos[hip];
    let forward = leg.normalize_or(Vec3::Z);
    let normal = forward.cross(Vec3::X).normalize_or(Vec3::Y);
    let out = if side == 0 { 1. } else { -1. };
    let along = 0.49 + out * (0.025 + 0.065 * sociability.clamp(0., 1.));
    let target = pose.pos[hip] + leg * along + (normal * 0.30 + Vec3::X * (0.085 * out)) * leg.length();
    let pole = Vec3::new(0.55 * out, -0.6, -0.55);
    solve_two_bone_ik(pose, shoulder, elbow, wrist, target, pole);
    let fingers = (forward - Vec3::X * (0.25 * out)).normalize_or(forward);
    orient_hand_frame(pose, side == 1, fingers, -normal);
    apply_grip_fingers(pose, Some(bind), side == 1, 0.12, false);
}

fn gesture(
    surface: &Surface, table: Table, pose: &mut BipPose, bind: &[[f32; 3]],
    side: usize, amount: f32,
) -> Option<Gaps> {
    let (shoulder, elbow, wrist, _, _) = ARMS[side];
    let thigh = Thigh::new(surface, pose, bind, side)?;
    let source = arm_snapshot(pose, side);
    let out = if side == 0 { 1. } else { -1. };
    // Open the palm inwards and lift on the stressed word. Keep the
    // fingertips near the body and the elbow out of the tabletop.
    let direction = thigh.normal * 0.174 - thigh.along * 0.038
        - thigh.lateral * (out * 0.037);
    let target = pose.pos[wrist] + direction * (amount / table.scale);
    let roll = Quat::from_axis_angle(thigh.along, -0.68 * out * amount);
    let pitch = Quat::from_axis_angle(thigh.lateral, -0.12 * amount);
    let rotation = pitch * roll * pose.dq[wrist];
    let pole = pose.pos[elbow] - pose.pos[shoulder];
    solve_two_bone_ik(pose, shoulder, elbow, wrist, target, pole);
    pose.rotate_subtree(wrist, rotation * pose.dq[wrist].inverse());
    if let Some(gap) = gaps(surface, &thigh, table, pose, bind, side)
        && gap.table >= 0.005 && gap.lowest() >= -0.003
    {
        return Some(gap);
    }
    restore_arm(pose, side, source);
    None
}

mod placement;
#[cfg(test)]
use placement::solve;

impl Support {
    pub(super) fn begin(&mut self, lib: &Library) {
        self.reports.clear();
        let source = lib.vertices.as_ptr() as usize;
        if source != self.source {
            self.models.clear();
            self.source = source;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step(
        &mut self, state: &mut State, req: &LiveHeroRequest<'_>, lib: &Library,
        mesh: &GpuMesh, bind: &[[f32; 3]], pose: &mut BipPose,
        elapsed: f64, eligible: bool, speaking: bool,
    ) {
        let Some(rich) = req.rich.filter(|_| bind.len() >= LIVE_POSE_JOINTS) else {
            *state = State::default();
            return;
        };
        let Some(input) = rich.interaction else {
            *state = State::default();
            return;
        };
        let Some((seat, table)) = input.seat.zip(input.table.and_then(|t| Table::new(req, t))) else {
            *state = State::default();
            return;
        };
        let free = eligible && rich.held_prop == HeldPropKind::None
            && matches!(rich.activity_hint, NpcActivityHint::SitCafe | NpcActivityHint::SitOffice)
            && matches!(rich.social_state, SocialState::None | SocialState::ChatListen | SocialState::ChatTalk)
            && matches!(rich.behavior.reaction, NpcReactionKind::None | NpcReactionKind::BriefNod)
            && rich.behavior.action_cue == NpcActionCue::None
            && input.hand.is_none() && input.carry.is_none() && input.bag.is_none()
            && input.cart.is_none() && input.bed.is_none() && input.sweep_footprint.is_none()
            && !input.paired_cups
            && input.hand_mass_kg == [0.; 2] && input.meal_bite == 0.
            && seat.weight.is_finite() && req.agent.speed < 0.12;
        let id = (rich.citizen_id, req.agent.model);
        let continuous = state.identity == Some(id) && elapsed > 0. && elapsed <= 0.1;
        if !continuous {
            *state = State { identity: Some(id), ..Default::default() };
        }
        let dt = if continuous { elapsed as f32 } else { 0. };
        let beat = if free && seat.weight >= 0.98 && rich.citizen_id != eo_sim::output::ID_NONE {
            state.speech.advance(req, table, dt, speaking)
        } else {
            state.speech = Speech::default();
            state.rest = [None, None];
            None
        };
        let supporting = state.speech.tail > 0.;
        let quiet = free && !speaking && !rich.behavior.is_speaking
            && rich.social_state != SocialState::ChatTalk && seat.weight >= 0.92;
        // Directed speech keeps the hands supported between beats. A
        // different gesture, grip or unpaired speech retains its own pose.
        state.age = if !free { 0. } else if supporting {
            0.25
        } else if quiet {
            (state.age + dt).min(0.25)
        } else {
            (state.age - dt).max(0.)
        };
        let weight = smoothstep(0., 0.25, state.age) * smoothstep(0.75, 0.995, seat.weight);
        if weight <= 0. && state.wrists == [None; 2] { return; }
        let surfaces = self.models.entry(id.1).or_insert_with(|| measure(lib, mesh, bind));
        for (i, surface) in surfaces.iter().enumerate() {
            if weight <= 0. { state.rest[i] = None; }
            let mut result = (weight > 0.).then(|| placement::place(
                surface, table, pose, bind, i, weight,
                &mut state.rest[i], input.sociability, supporting,
            )).flatten();
            let mut stroke = 0.;
            if let Some((gap, _)) = &mut result {
                if let Some((side, amount)) = beat && side == i && amount > 0.
                    && let Some(lifted) = gesture(surface, table, pose, bind, i, amount)
                {
                    *gap = lifted;
                    stroke = amount;
                }
            }
            // The final free sample still belongs to the same release
            // arc. Clear a penetrating fingertip on that sample only,
            // without claiming a new rest or touching a newly busy arm.
            let released = if free && weight <= 0. && state.wrists[i].is_some()
                && let Some(thigh) = Thigh::new(surface, pose, bind, i)
                && let Some(gap) = measure_clearance(surface, &thigh, table, pose, bind, i, true)
                && gap.lowest() * table.scale < 0.0015
            {
                let before = pose.pos[ARMS[i].2];
                placement::clear_partial(surface, &thigh, table, pose, bind, i, gap)
                    .map(|g| (g, before.distance(pose.pos[ARMS[i].2]) * table.scale))
            } else { None };
            let wrist = pose.pos[ARMS[i].2];
            let wrist_speed_m_s = state.wrists[i].take()
                .map(|old| wrist.distance(old) * table.scale / elapsed as f32);
            let (gap, correction_m, weight) = if let Some((gap, correction)) = result {
                state.wrists[i] = Some(wrist);
                (gap, correction, weight)
            } else if let Some((gap, correction)) = released {
                (gap, correction, 0.)
            } else if wrist_speed_m_s.is_some()
                && let Some(thigh) = Thigh::new(surface, pose, bind, i)
                && let Some(gap) = gaps(surface, &thigh, table, pose, bind, i)
            {
                (gap, 0., 0.)
            } else { continue };
            self.reports.push(LapReport {
                citizen: id.0, model: id.1, right: i == 1, weight, correction_m,
                gesture: stroke,
                requested_gesture: beat.filter(|(side, _)| *side == i).map_or(0., |(_, amount)| amount),
                pad_span_m: gap.separation.length() * table.scale,
                longitudinal_span_m: gap.longitudinal * table.scale,
                palm_over_cloth: gap.projected, palm_gap_m: gap.palm * table.scale,
                finger_gap_m: gap.fingers.map(|x| x * table.scale),
                table_clearance_m: gap.table, wrist_speed_m_s,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuAgent;
    use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
    use eo_sim::interaction::{HandTarget, InteractionPose, SeatTarget};
    use eo_sim::output::NpcRichState;

    fn pad(joint: usize, point: Vec3) -> AgentVertex {
        AgentVertex {
            pos: point.to_array(), joints: [joint as u8, 0, 0, 0],
            weights: [255, 0, 0, 0], ..Default::default()
        }
    }

    fn fixture() -> (BipPose, Surface) {
        let bind = canonical_bip_bind();
        let mut pose = BipPose::bind(&bind);
        let quarter = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        pose.rotate_subtree(J_L_THIGH, quarter);
        let hip = pose.pos[J_L_THIGH];
        let wrist = hip + Vec3::new(0., 0.16, 0.175);
        solve_two_bone_ik(&mut pose, J_L_UARM, J_L_FARM, J_L_HAND, wrist, Vec3::X);
        pose.rotate_subtree(J_L_HAND, quarter * pose.dq[J_L_HAND].inverse());
        let palm = Vec3::from(bind[J_L_HAND]) + Vec3::new(0., -0.04, -0.02);
        let thigh = hip + Vec3::new(0., -0.215, 0.095);
        (pose, Surface {
            thigh: vec![pad(J_L_THIGH, thigh)],
            hand: vec![(pad(J_L_HAND, palm), false)],
        })
    }

    #[test]
    fn lap_places_a_material_pad_without_moving_the_other_arm() {
        let bind = canonical_bip_bind();
        let (mut pose, surface) = fixture();
        let table = Table {
            origin: Vec3::ZERO, rot: Quat::IDENTITY, scale: 1.,
            center: Vec3::new(0., 1.10, 0.84), radius: 0.34, low: 1.08, high: 1.12,
        };
        let original = pose.pos[J_R_HAND];
        let (gap, correction) = solve(&surface, table, &mut pose, &bind, 0, 1.).unwrap();
        assert!((gap.palm - 0.0015).abs() < 0.0002);
        assert!(gap.table > 0.005 && correction > 0.03);
        assert_eq!(pose.pos[J_R_HAND], original);
        assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
    }

    #[test]
    fn lap_levels_a_low_finger_without_floating_the_palm() {
        let bind = canonical_bip_bind();
        let (mut pose, mut surface) = fixture();
        let hip = pose.pos[J_L_THIGH];
        // A long finger arrives well before the palm. Use a continuous
        // row of separate cloth samples to include the pitched fingertip.
        surface.thigh = (0..14).map(|k| {
            pad(J_L_THIGH, hip + Vec3::new(0., -0.15 - 0.016 * k as f32, 0.095))
        }).collect();
        let finger = Vec3::from(bind[J_L_HAND]) + Vec3::new(0., -0.15, -0.09);
        surface.hand.push((pad(J_L_HAND + 9, finger), true));
        let table = Table {
            origin: Vec3::ZERO, rot: Quat::IDENTITY, scale: 1.,
            center: Vec3::new(0., 1.10, 0.84), radius: 0.34, low: 1.08, high: 1.12,
        };
        let thigh = Thigh::new(&surface, &pose, &bind, 0).unwrap();
        let before = gaps(&surface, &thigh, table, &pose, &bind, 0).unwrap();
        assert!(before.palm - before.fingers.unwrap() > 0.06);
        let (after, _) = solve(&surface, table, &mut pose, &bind, 0, 1.).unwrap();
        assert!((0. ..=0.010).contains(&after.palm), "palm gap {}", after.palm);
        assert!((0. ..=0.005).contains(&after.fingers.unwrap()));
        assert!(after.table >= 0.005);
        assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
    }

    #[test]
    fn lap_aligns_a_low_pad_beside_the_palm() {
        let bind = canonical_bip_bind();
        let (mut pose, mut surface) = fixture();
        let hip = pose.pos[J_L_THIGH];
        surface.thigh.clear();
        for x in -4..=4 {
            for z in 5..=12 {
                let cloth = hip + Vec3::new(x as f32 * CELL, -(z as f32) * CELL, 0.095);
                surface.thigh.push(pad(J_L_THIGH, cloth));
            }
        }
        // The low pad is beside the palm. Its longitudinal separation
        // alone is zero, even though its signed gap differs by 60 mm.
        let finger = Vec3::from(bind[J_L_HAND]) + Vec3::new(0.044, -0.04, -0.08);
        surface.hand.push((pad(J_L_HAND + 1, finger), true));
        let table = Table {
            origin: Vec3::ZERO, rot: Quat::IDENTITY, scale: 1.,
            center: Vec3::new(0., 1.10, 0.84), radius: 0.34, low: 1.08, high: 1.12,
        };
        let thigh = Thigh::new(&surface, &pose, &bind, 0).unwrap();
        let before = gaps(&surface, &thigh, table, &pose, &bind, 0).unwrap();
        assert!(before.longitudinal.abs() < 1e-5);
        assert!((before.palm - before.fingers.unwrap() - 0.06).abs() < 1e-5);
        let (after, _) = solve(&surface, table, &mut pose, &bind, 0, 1.).unwrap();
        assert!((-0.003..=0.015).contains(&after.palm));
        assert!(after.fingers.is_some_and(|f| (-0.003..=0.010).contains(&f)));
        assert!(after.table >= 0.005);
        assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
    }

    #[test]
    fn lap_release_lifts_a_low_digit_without_changing_the_supported_wrist() {
        let bind = canonical_bip_bind();
        let (mut pose, mut surface) = fixture();
        let finger = Vec3::from(bind[J_L_HAND]) + Vec3::new(0., -0.04, -0.076);
        surface.hand.push((pad(J_L_HAND + 1, finger), true));
        let table = Table {
            origin: Vec3::ZERO, rot: Quat::IDENTITY, scale: 1.,
            center: Vec3::new(0., 1.10, 0.84), radius: 0.34, low: 1.08, high: 1.12,
        };
        let thigh = Thigh::new(&surface, &pose, &bind, 0).unwrap();
        let before = measure_clearance(&surface, &thigh, table, &pose, &bind, 0, true).unwrap();
        assert!(before.fingers.unwrap() < -0.003 && before.palm > 0.);
        let wrist = pose.pos[J_L_HAND];
        let other = arm_snapshot(&pose, 1);
        let actual = placement::clear_partial(&surface, &thigh, table, &mut pose, &bind, 0, before).unwrap();
        let observed = measure_clearance(&surface, &thigh, table, &pose, &bind, 0, true).unwrap();
        assert_eq!(observed.fingers, actual.fingers);
        assert!(observed.fingers.unwrap() >= -0.003 && observed.table >= 0.005);
        assert!(wrist.distance(pose.pos[J_L_HAND]) < 0.002);
        assert_eq!(arm_snapshot(&pose, 1), other);
        assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
    }

    #[test]
    fn lap_declines_a_blocked_reach() {
        let bind = canonical_bip_bind();
        let (mut pose, surface) = fixture();
        let source = pose.clone();
        let table = Table {
            origin: Vec3::ZERO, rot: Quat::IDENTITY, scale: 1.,
            center: Vec3::new(0., 1.02, 0.38), radius: 0.34, low: 1., high: 1.04,
        };
        assert!(solve(&surface, table, &mut pose, &bind, 0, 1.).is_none());
        assert_eq!(source.pos, pose.pos);
        assert_eq!(source.dq, pose.dq);
    }

    #[test]
    #[ignore = "requires local EO_GRP24B, EO_REPO_ROOT and the installed motion packs"]
    fn lap_real_lounge_rigs_hold_through_a_quiet_turn() {
        use crate::pose_pool::LivePosePool;
        use std::path::PathBuf;
        let repo = PathBuf::from(std::env::var_os("EO_REPO_ROOT").unwrap());
        let group = PathBuf::from(std::env::var_os("EO_GRP24B").unwrap());
        let lib = crate::library::cook_lob_sample(&repo, &group.join("actor"), &group.join("fit"), 1)
            .expect("original fitted actor");
        let fitted = lib.meta.metahuman_actor.as_ref().unwrap().portrait_model().unwrap();
        let generated = lib.meta.people_models.iter().copied().find(|&m| m == 21)
            .expect("original generated resident");
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) { crate::npc_live_motion::set_enabled(self.0); }
        }
        let _restore = Restore(crate::npc_live_motion::enabled());
        crate::npc_live_motion::set_enabled(true);
        for (id, model, scale, x, yaw) in [
            (8, fitted, 1.0069517, 1.08, -std::f32::consts::FRAC_PI_2),
            (547, generated, 0.9042249, -1.08, std::f32::consts::FRAC_PI_2),
        ] {
            let agent = GpuAgent {
                pos: [x, 0., 0.], rot: Quat::from_rotation_y(yaw).to_array(),
                model, scale, clip: crate::CLIP_IDLE, ..Default::default()
            };
            let mut pool = LivePosePool::new(1);
            let mut rich = NpcRichState {
                citizen_id: id, walker_id: eo_sim::life::RESIDENT_WALKER_ID_BASE + id,
                activity_hint: NpcActivityHint::SitCafe, interior_y: 0.,
                interaction: Some(InteractionPose {
                    seat: Some(SeatTarget { point: [x, 0.45, 0.], yaw, weight: 1.,
                        ..Default::default() }),
                    // TableTarget locates the slab, not the whole piece of
                    // furniture. Match the midpoint emitted by Slab::local.
                    table: Some(TableTarget { center: [0., (0.672 + 0.74) * 0.5, 0.], radius: 0.54,
                        underside: 0.672, top: 0.74 }),
                    ..Default::default()
                }),
                ..Default::default()
            };
            assert!(rich.interaction.unwrap().table.unwrap().valid());
            let mut violations = Vec::new();
            for tick in 0..=180 {
                let speaking = (90..120).contains(&tick);
                rich.behavior.is_speaking = speaking;
                rich.social_state = if speaking { SocialState::ChatTalk } else { SocialState::ChatListen };
                let req = LiveHeroRequest {
                    citizen_key: u64::from(id), agent_index: 0, agent: &agent,
                    rich: Some(&rich), region_origin: [0.; 2], dist_to_cam: 2.,
                    seated_wheel_local: None, seated_steer_rad: 0., ev100: 12., cold_fog: 0.,
                    rain_wetness: 0., wind_world: Vec3::ZERO, dna: None,
                    emit_strands: false, pose_override: None,
                };
                pool.evaluate(&lib, &[req], f64::from(tick) / 60., |_, _| 0.);
                let reports = pool.lap_reports();
                for r in reports {
                    if tick >= 45 && let Some(speed) = r.wrist_speed_m_s {
                        if !(speed < 1. && r.palm_gap_m >= -0.003
                            && r.finger_gap_m.is_none_or(|g| g >= -0.003)
                            && r.table_clearance_m >= 0.005)
                        {
                            violations.push((tick, *r));
                        }
                    }
                }
                if (45..90).contains(&tick) || tick >= 150 {
                    assert_eq!(reports.len(), 2, "resident {id} tick {tick}: {reports:?}");
                    for r in reports {
                        assert_eq!(r.weight, 1.);
                        assert!(r.palm_over_cloth);
                        assert!((-0.003..=0.015).contains(&r.palm_gap_m)
                            && r.finger_gap_m.is_some_and(|v| (-0.003..=0.010).contains(&v))
                            && r.table_clearance_m >= 0.005, "tick {tick}: {r:?}");
                    }
                } else if (107..120).contains(&tick) {
                    assert!(reports.is_empty(), "unexpected hand constraint at {tick}: {reports:?}");
                }
            }
            assert!(violations.is_empty(), "resident {id}: {violations:?}");
        }
    }

    #[test]
    fn lap_directed_speech_lifts_one_hand_and_returns_after_a_cut() {
        let bind = canonical_bip_bind();
        let agent = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let lib = Library::default();
        let mesh = GpuMesh::default();
        let mut support = Support::default();
        support.begin(&lib);
        let mut base = fixture().0;
        let mut surfaces = [Surface::default(), Surface::default()];
        for side in 0..2 {
            let (shoulder, elbow, wrist, hip, _) = ARMS[side];
            let quarter = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
            if side == 1 {
                base.rotate_subtree(hip, quarter);
                let target = base.pos[hip] + Vec3::new(0., 0.16, 0.175);
                solve_two_bone_ik(&mut base, shoulder, elbow, wrist, target, Vec3::NEG_X);
                base.rotate_subtree(wrist, quarter * base.dq[wrist].inverse());
            }
            let palm = Vec3::from(bind[wrist]) + Vec3::new(0., -0.04, -0.02);
            surfaces[side].hand.push((pad(wrist, palm), false));
            for x in -4..=4 {
                for z in 4..=12 {
                    let point = base.pos[hip] + Vec3::new(x as f32 * CELL, -z as f32 * CELL, 0.095);
                    surfaces[side].thigh.push(pad(hip, point));
                }
            }
        }
        support.models.insert(agent.model, surfaces);
        let mut state = State::default();
        let mut rich = NpcRichState {
            citizen_id: 8, activity_hint: NpcActivityHint::SitCafe,
            social_state: SocialState::ChatListen, interaction: Some(InteractionPose {
                seat: Some(SeatTarget { weight: 1., ..Default::default() }),
                table: Some(TableTarget {
                    center: [0., 1.10, 0.84], radius: 0.34, underside: 1.08, top: 1.12,
                }),
                ..Default::default()
            }), ..Default::default()
        };
        let mut peak = 0_f32;
        for tick in 0..120 {
            let talking = (30..49).contains(&tick);
            rich.behavior.is_speaking = talking;
            rich.behavior.speaking_emphasis = if talking { 0.8 } else { 0. };
            rich.behavior.conversation_partner_pos = if tick < 49 {
                [0.3, 1.3, 1.6]
            } else { [f64::NAN; 3] };
            rich.social_state = if talking { SocialState::ChatTalk } else { SocialState::ChatListen };
            let req = LiveHeroRequest {
                citizen_key: 8, agent_index: 0, agent: &agent, rich: Some(&rich),
                region_origin: [0.; 2], dist_to_cam: 2., seated_wheel_local: None,
                seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
                wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
            };
            let mut pose = base.clone();
            if talking {
                // The ambient speech layer reaches with both arms. Only
                // one should leave its own support and only for the beat.
                for &(shoulder, _, _, _, _) in &ARMS {
                    pose.rotate_subtree(shoulder, Quat::from_rotation_x(-0.8));
                }
            }
            support.begin(&lib);
            support.step(&mut state, &req, &lib, &mesh, &bind, &mut pose, 1. / 60., true, false);
            if tick < 24 { continue; }
            assert_eq!(support.reports.len(), 2, "tick {tick}");
            let [left, right] = &support.reports[..] else { unreachable!() };
            assert!(left.table_clearance_m >= 0.005 && right.table_clearance_m >= 0.005);
            assert_eq!(right.gesture, 0.);
            assert!((right.palm_gap_m - 0.0015).abs() < 0.001);
            assert!(left.wrist_speed_m_s.unwrap() < 1.);
            assert!(right.wrist_speed_m_s.unwrap() < 1.);
            assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
            if tick >= 75 || tick < 30 {
                assert_eq!(left.gesture, 0.);
                assert!((left.palm_gap_m - 0.0015).abs() < 0.001);
            }
            peak = peak.max(left.palm_gap_m);
        }
        assert!(peak > 0.09, "peak {peak}");
    }

    #[test]
    fn lap_releases_during_speech_and_never_overrides_a_grip() {
        let bind = canonical_bip_bind();
        let agent = GpuAgent {
            pos: [120., 0., -25.], rot: Quat::IDENTITY.to_array(), scale: 1.,
            ..Default::default()
        };
        let table = TableTarget {
            center: [0., 1.10, 0.84], radius: 0.34, underside: 1.08, top: 1.12,
        };
        let mut rich = NpcRichState {
            citizen_id: 8, activity_hint: NpcActivityHint::SitCafe,
            social_state: SocialState::ChatListen, interaction: Some(InteractionPose {
                seat: Some(SeatTarget { weight: 1., ..Default::default() }),
                table: Some(table), ..Default::default()
            }), ..Default::default()
        };
        let lib = Library::default();
        let mesh = GpuMesh::default();
        let mut support = Support::default();
        support.begin(&lib);
        support.models.insert(agent.model, [fixture().1, Surface::default()]);
        let mut state = State::default();
        let mut previous = 0.;
        for tick in 0..36 {
            let mut pose = fixture().0;
            if tick == 35 {
                rich.interaction.as_mut().unwrap().hand = Some(HandTarget::default());
            }
            let req = LiveHeroRequest {
                citizen_key: 8, agent_index: 0, agent: &agent, rich: Some(&rich),
                region_origin: [120., -25.], dist_to_cam: 1., seated_wheel_local: None,
                seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
                wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
            };
            support.begin(&lib);
            support.step(&mut state, &req, &lib, &mesh, &bind, &mut pose, 1. / 60., true, tick >= 18);
            let weight = support.reports.first().map_or(0., |r| r.weight);
            if tick == 17 { assert_eq!(weight, 1.); }
            if tick == 18 { assert!(weight > 0.9 && weight < previous); }
            if tick >= 33 { assert_eq!(weight, 0.); }
            if tick == 35 { assert_eq!(pose.pos, fixture().0.pos); }
            previous = weight;
        }
    }
}
