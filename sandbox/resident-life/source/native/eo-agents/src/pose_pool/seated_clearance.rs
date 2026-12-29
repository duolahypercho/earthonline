//! The last seated arm pass. The chair is measured in the seat frame.
//! The table and released object come from the native interaction record.
//! Never move a loaded arm, a planted foot, the torso or an emitted prop.
use super::{
    BipPose, GpuAgent, J_L_HAND, J_R_HAND, LIVE_POSE_JOINTS, Library, LiveHeroRequest,
    interaction::world_point, solve_two_bone_ik,
};
use crate::{AgentVertex, GpuMesh};
use eo_sim::interaction::{HandAction, SeatSupport, TableTarget};
use eo_sim::output::{HeldPropKind, NpcActivityHint};
use glam::{Quat, Vec3};
use std::{collections::HashMap, sync::Arc};

const WRISTS: [usize; 2] = [J_L_HAND, J_R_HAND];
const MARGIN: f32 = 0.003;

#[derive(Default)]
pub(super) struct Support {
    seats: HashMap<u64, Seat>,
    arms: HashMap<u32, [Vec<AgentVertex>; 2]>,
    source: usize,
}

struct Seat {
    source: Arc<[[Vec3; 3]]>,
    back: Vec<Face>,
    previous: [Option<Vec3>; 2],
    bend: [f32; 2],
    actor: Option<(u32, u32)>,
    seen: bool,
    last: f64,
}

struct Face {
    origin: Vec3,
    normal: Vec3,
    ab: Vec3,
    ac: Vec3,
    low: Vec3,
    high: Vec3,
}

impl Face {
    fn new([a, b, c]: [Vec3; 3]) -> Option<Self> {
        // Same inward rear panel as the indexed skin crossing audit.
        // The pan, its underside and the rear shell belong to other passes.
        if ![a, b, c].iter().all(|p| p.is_finite() && p.y > 0.015 && p.z < -0.12) {
            return None;
        }
        let (ab, ac) = (b - a, c - a);
        let normal = ab.cross(ac).try_normalize()?;
        (normal.z > 0.8).then_some(Self {
            origin: a, normal, ab, ac, low: a.min(b).min(c), high: a.max(b).max(c),
        })
    }

    fn gap(&self, p: Vec3) -> Option<f32> {
        if p.x < self.low.x || p.x > self.high.x || p.y < self.low.y || p.y > self.high.y
            || p.z > self.high.z + MARGIN {
            return None;
        }
        let d = p - self.origin;
        let area = self.ab.x * self.ac.y - self.ab.y * self.ac.x;
        let u = (d.x * self.ac.y - d.y * self.ac.x) / area;
        let v = (self.ab.x * d.y - self.ab.y * d.x) / area;
        (u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001).then_some(d.dot(self.normal))
    }
}

fn measure_arms(lib: &Library, mesh: &GpuMesh) -> [Vec<AgentVertex>; 2] {
    let mut arms = [Vec::new(), Vec::new()];
    let first = mesh.first_index as usize;
    let Some(end) = first.checked_add(mesh.index_count as usize) else { return arms };
    let Some(indices) = lib.indices.get(first..end) else { return arms };
    let mut ids = indices.to_vec();
    ids.sort_unstable();
    ids.dedup();
    for local in ids {
        let Ok(index) = usize::try_from(i64::from(mesh.base_vertex) + i64::from(local)) else { continue };
        let Some(v) = lib.vertices.get(index) else { continue };
        if !Vec3::from(v.pos).is_finite() || v.weights.iter().map(|&w| u16::from(w)).sum::<u16>() != 255
            || v.joints.iter().any(|&j| usize::from(j) >= LIVE_POSE_JOINTS) {
            continue;
        }
        for (side, wrist) in WRISTS.into_iter().enumerate() {
            let weight = v.joints.into_iter().zip(v.weights)
                .filter(|&(j, _)| (wrist - 2..=wrist + 15).contains(&usize::from(j)))
                .map(|(_, w)| u16::from(w)).sum::<u16>();
            if weight >= 128 {
                arms[side].push(*v);
            }
        }
    }
    arms
}

fn skin(v: &AgentVertex, pose: &BipPose, bind: &[[f32; 3]]) -> Vec3 {
    let mut p = Vec3::ZERO;
    for (joint, weight) in v.joints.into_iter().zip(v.weights) {
        if weight == 0 { continue; }
        let j = usize::from(joint);
        p += (pose.pos[j] + pose.dq[j] * (Vec3::from(v.pos) - Vec3::from(bind[j])))
            * (f32::from(weight) / 255.);
    }
    p
}

#[derive(Clone, Copy)]
struct Body {
    root: Vec3,
    rot: Quat,
    scale: f32,
}

impl Body {
    fn new(a: &GpuAgent) -> Option<Self> {
        let root = Vec3::from(a.pos);
        let rot = Quat::from_array(a.rot);
        (root.is_finite() && rot.is_finite() && rot.length_squared() > 0.9
            && a.scale.is_finite() && a.scale > 0.).then(|| Self {
                root, rot: rot.normalize(), scale: a.scale,
            })
    }

    fn world(self, p: Vec3) -> Vec3 {
        self.root + self.rot * (p * self.scale)
    }

    fn local(self, p: Vec3) -> Vec3 {
        self.rot.inverse() * (p - self.root) / self.scale
    }
}

/// A pure elbow swivel changes neither the wrist point nor its world frame.
/// Measure the blended sleeve and skin, not the elbow joint alone.
fn clear_back(
    pose: &mut BipPose, bind: &[[f32; 3]], skin_points: &[AgentVertex], wrist: usize,
    body: Body, chair: Vec3, yaw: f32, faces: &[Face], bend: &mut f32, dt: f32,
) {
    let inverse = Quat::from_rotation_y(-yaw);
    let gap = |pose: &BipPose| {
        let mut low = MARGIN;
        for v in skin_points {
            let p = inverse * (body.world(skin(v, pose, bind)) - chair);
            for f in faces {
                if let Some(d) = f.gap(p) { low = low.min(d); }
            }
        }
        low
    };
    let shoulder = wrist - 2;
    let Some(axis) = (pose.pos[wrist] - pose.pos[shoulder]).try_normalize() else { return };
    let base = gap(pose);
    if base >= MARGIN && *bend == 0. { return; }
    let original = pose.clone();
    let mut best = f32::NEG_INFINITY;
    let mut angle = *bend;
    let range = 4. * dt;
    let mut trial = original.clone();
    for step in 0..=10 {
        for sign in [-1., 1.] {
            let a = sign * step as f32 * 0.025;
            if (a - *bend).abs() > range { continue; }
            trial.clone_from(&original);
            let turn = Quat::from_axis_angle(axis, a);
            trial.rotate_subtree(shoulder, turn);
            trial.rotate_subtree(wrist, turn.inverse());
            let d = gap(&trial);
            if d > best {
                best = d;
                angle = a;
                pose.clone_from(&trial);
            }
            if best >= MARGIN { break; }
        }
        if best >= MARGIN { break; }
    }
    *bend = angle;
}

/// The release is free only after custody has passed to the tabletop.
/// Protect the top until the whole hand is outside the rim. During the
/// return the supported cup and the fingers' local rotations stay put.
fn withdraw(
    pose: &mut BipPose, bind: &[[f32; 3]], skin_points: &[AgentVertex], wrist: usize,
    body: Body, center: Vec3, table: TableTarget, previous: Vec3, dt: f32,
) {
    let Some(outward) = (body.root - center).with_y(0.).try_normalize() else { return };
    let mut low = f32::INFINITY;
    let mut edge = f32::INFINITY;
    for v in skin_points {
        if !v.joints.into_iter().zip(v.weights).any(|(j, w)| w != 0 && usize::from(j) >= wrist) {
            continue;
        }
        let point = body.world(skin(v, pose, bind));
        low = low.min(point.y);
        edge = edge.min((point - center).dot(outward) - table.radius);
    }
    if !low.is_finite() || !edge.is_finite() { return; }
    let now = body.world(pose.pos[wrist]);
    let shoulder = wrist - 2;
    let elbow = wrist - 1;
    let length = pose.pos[shoulder].distance(pose.pos[elbow]) + pose.pos[elbow].distance(pose.pos[wrist]);
    let travel = length * body.scale * 3.8 * dt;
    if !travel.is_finite() || travel <= 0. { return; }
    let goal = now + outward * (MARGIN - edge).max(0.);
    let prior_edge = edge + (previous - now).dot(outward);
    let mut delta = (goal - previous).clamp_length_max(travel);
    if prior_edge < MARGIN && edge < MARGIN {
        // Reserve clearance in the same travel budget before spending its
        // remaining length on retreat. Do not cut the corner diagonally.
        let rise = (table.top + MARGIN - low + now.y - previous.y).min(travel);
        if delta.y < rise {
            let horizontal = (travel * travel - rise * rise).max(0.).sqrt();
            delta = (goal - previous).with_y(0.).clamp_length_max(horizontal).with_y(rise);
        }
    }
    let next = previous + delta;
    if next.distance_squared(now) < 1e-10 { return; }
    let axis = (pose.pos[wrist] - pose.pos[shoulder]).normalize_or(Vec3::Z);
    let upper = pose.pos[elbow] - pose.pos[shoulder];
    let pole = upper - axis * upper.dot(axis);
    if pole.length_squared() < 1e-6 { return; }
    let orientation = pose.dq[wrist];
    solve_two_bone_ik(pose, shoulder, elbow, wrist, body.local(next), pole);
    pose.rotate_subtree(wrist, orientation * pose.dq[wrist].inverse());
}

impl Support {
    pub(super) fn bind(&mut self, key: u64, chair: Option<&Arc<[[Vec3; 3]]>>) {
        let Some(source) = chair else {
            self.seats.remove(&key);
            return;
        };
        if self.seats.get(&key).is_some_and(|seat| Arc::ptr_eq(&seat.source, source)) {
            return;
        }
        self.seats.insert(key, Seat {
            source: source.clone(), back: source.iter().copied().filter_map(Face::new).collect(),
            previous: [None; 2], bend: [0.; 2], actor: None, seen: false, last: f64::NAN,
        });
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    pub(super) fn prune(&mut self, now: f64) {
        self.seats.retain(|_, seat| {
            if std::mem::take(&mut seat.seen) { seat.last = now; }
            (0. ..4.).contains(&(now - seat.last))
        });
    }

    pub(super) fn step(
        &mut self, req: &LiveHeroRequest<'_>, lib: &Library, mesh: &GpuMesh,
        bind: &[[f32; 3]], pose: &mut BipPose, elapsed: f64,
    ) {
        let Some(slot) = self.seats.get_mut(&req.citizen_key) else { return };
        let Some(rich) = req.rich else { return };
        let Some(input) = rich.interaction else { return };
        let Some(seat) = input.seat else { return };
        if !rich.interior_y.is_finite() || req.agent.flags & crate::AGENT_PLAYER != 0
            || !matches!(seat.support, SeatSupport::Fixed | SeatSupport::Chair(_))
            || seat.weight < 0.98 || !seat.weight.is_finite() || !seat.yaw.is_finite()
            || !matches!(rich.activity_hint, NpcActivityHint::SitCafe | NpcActivityHint::SitDrink
                | NpcActivityHint::SitOffice | NpcActivityHint::SitPhone)
            || !req.agent.speed.is_finite() || req.agent.speed.abs() >= 0.12
            || bind.len() != LIVE_POSE_JOINTS || input.carry.is_some() || input.bag.is_some()
            || input.cart.is_some() || input.bed.is_some() || input.sweep_footprint.is_some()
            || input.pickup_deck.is_some() || input.serve_deck.is_some() || input.paired_cups
            || rich.held_prop != HeldPropKind::None && input.hand.is_none()
        { return; }
        let Some(body) = Body::new(req.agent) else { return };
        let chair = world_point(req.region_origin, seat.point);
        if !chair.is_finite() || body.root.distance(chair) > 1.6 * body.scale { return; }
        slot.seen = true;
        let actor = (rich.citizen_id, req.agent.model);
        let continuous = slot.actor == Some(actor) && elapsed > 0. && elapsed <= 0.1;
        if !continuous {
            slot.previous = [None; 2];
            slot.bend = [0.; 2];
        }
        slot.actor = Some(actor);
        let dt = if continuous { elapsed as f32 } else { 1. / 60. };
        let source = lib.vertices.as_ptr() as usize;
        if self.source != source {
            self.arms.clear();
            self.source = source;
        }
        let arms = self.arms.entry(req.agent.model).or_insert_with(|| measure_arms(lib, mesh));
        for (side, wrist) in WRISTS.into_iter().enumerate() {
            let hand = input.hand.filter(|h| h.left == (side == 0));
            if input.hand_mass_kg[side] == 0. && !arms[side].is_empty() {
                if let Some(h) = hand {
                    if h.action == HandAction::Release && rich.held_prop == HeldPropKind::None
                        && h.object_id != 0 && rich.set_down.iter().all(|v| v.is_finite())
                        && let Some(table) = input.table.filter(TableTarget::valid)
                        && let Some(previous) = slot.previous[side]
                    {
                        let center = world_point(req.region_origin, table.center);
                        let cup = world_point(req.region_origin, rich.set_down);
                        let target = world_point(req.region_origin, h.point);
                        if target.distance(cup) <= 0.01 && (cup - center).with_y(0.).length() <= table.radius
                            && cup.y >= table.top {
                            withdraw(pose, bind, &arms[side], wrist, body, center, table, previous, dt);
                        }
                    }
                    slot.bend[side] = 0.;
                } else if !slot.back.is_empty() {
                    clear_back(pose, bind, &arms[side], wrist, body, chair, seat.yaw,
                        &slot.back, &mut slot.bend[side], dt);
                }
            }
            slot.previous[side] = Some(body.world(pose.pos[wrist]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::interaction::{HandTarget, InteractionPose, SeatTarget};
    use eo_sim::output::NpcRichState;

    fn fixture() -> (Library, GpuMesh, [[f32; 3]; LIVE_POSE_JOINTS], Arc<[[Vec3; 3]]>) {
        let mut lib = Library::default();
        let mut bind = [[0.; 3]; LIVE_POSE_JOINTS];
        for (wrist, shoulder, elbow, hand) in [
            (J_L_HAND, [0.09, 0.96, -0.06], [0.19, 0.75, -0.204], [0.12, 0.63, 0.04]),
            (J_R_HAND, [-0.1, 1.09, 0.], [-0.18, 0.90, 0.10], [-0.18, 0.78, 0.32]),
        ] {
            bind[wrist - 2] = shoulder;
            bind[wrist - 1] = elbow;
            bind[wrist] = hand;
            bind[wrist + 1] = [hand[0], hand[1] - 0.04, hand[2] + 0.04];
        }
        for (joint, pos) in [
            (J_L_HAND - 1, bind[J_L_HAND - 1]),
            (J_R_HAND, bind[J_R_HAND]),
            (J_R_HAND + 1, bind[J_R_HAND + 1]),
        ] {
            lib.vertices.push(AgentVertex {
                pos, joints: [joint as u8, 0, 0, 0], weights: [255, 0, 0, 0],
                ..Default::default()
            });
        }
        lib.indices = vec![0, 1, 2];
        let mesh = GpuMesh { index_count: 3, ..Default::default() };
        let a = Vec3::new(-0.25, 0.02, -0.20);
        let b = Vec3::new(0.25, 0.02, -0.20);
        let c = Vec3::new(0.25, 0.43, -0.20);
        let d = Vec3::new(-0.25, 0.43, -0.20);
        (lib, mesh, bind, Arc::from([[a,b,c], [a,c,d]]))
    }

    fn request<'a>(actor: &'a GpuAgent, rich: &'a NpcRichState) -> LiveHeroRequest<'a> {
        LiveHeroRequest {
            citizen_key: 1, agent_index: 0, agent: actor, rich: Some(rich),
            region_origin: [0.; 2], dist_to_cam: 1., seated_wheel_local: None,
            seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
            wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
        }
    }

    fn drinking() -> NpcRichState {
        NpcRichState {
            citizen_id: 4, interior_y: 0., activity_hint: NpcActivityHint::SitDrink,
            held_prop: HeldPropKind::CoffeeCup,
            interaction: Some(InteractionPose {
                seat: Some(SeatTarget {
                    point: [0., 0.46, 0.], yaw: 0., weight: 1., support: SeatSupport::Fixed,
                }),
                hand: Some(HandTarget {
                    action: HandAction::Drink, object_id: 21, left: false, weight: 1.,
                    point: [0., 0.815, 0.5],
                    ..Default::default()
                }),
                hand_mass_kg: [0., 0.045],
                table: Some(TableTarget {
                    center: [0., 0.72, 0.66], radius: 0.34, top: 0.74, underside: 0.70,
                }),
                ..Default::default()
            }), ..Default::default()
        }
    }

    #[test]
    fn free_elbow_clears_the_back_without_moving_the_grip_or_feet() {
        let (lib, mesh, bind, back) = fixture();
        let actor = GpuAgent { scale: 1., rot: Quat::IDENTITY.to_array(), ..Default::default() };
        let mut support = Support::default();
        support.bind(1, Some(&back));
        let rich = drinking();
        let mut pose = BipPose::bind(&bind);
        let before = pose.clone();
        for _ in 0..4 {
            pose.clone_from(&before);
            support.step(&request(&actor, &rich), &lib, &mesh, &bind, &mut pose, 1. / 60.);
        }
        assert!(pose.pos[J_L_HAND - 1].z > -0.20);
        assert!(pose.pos[J_L_HAND].distance(before.pos[J_L_HAND]) < 1e-6);
        assert!(pose.dq[J_L_HAND].angle_between(before.dq[J_L_HAND]) < 1e-5);
        assert_eq!(pose.pos[J_R_HAND - 2..], before.pos[J_R_HAND - 2..]);
        assert_eq!(pose.dq[J_R_HAND - 2..], before.dq[J_R_HAND - 2..]);
        support.prune(1.);
        support.bind(1, Some(&back));
        assert_ne!(support.seats[&1].bend[0], 0.);
        support.bind(1, None);
        assert!(support.seats.is_empty());
    }

    #[test]
    fn released_hand_retreats_over_the_measured_edge_and_skips_rise() {
        let (lib, mesh, bind, back) = fixture();
        let actor = GpuAgent { scale: 1., rot: Quat::IDENTITY.to_array(), ..Default::default() };
        let mut support = Support::default();
        support.bind(1, Some(&back));
        let mut rich = drinking();
        let mut pose = BipPose::bind(&bind);
        support.step(&request(&actor, &rich), &lib, &mesh, &bind, &mut pose, 0.);
        let initial = pose.pos[J_R_HAND];
        rich.held_prop = HeldPropKind::None;
        rich.set_down = [0., 0.812, 0.5];
        let input = rich.interaction.as_mut().unwrap();
        input.hand_mass_kg = [0.; 2];
        input.hand.as_mut().unwrap().action = HandAction::Release;
        for _ in 0..4 {
            let mut sample = BipPose::bind(&bind);
            support.step(&request(&actor, &rich), &lib, &mesh, &bind, &mut sample, 1. / 60.);
            pose = sample;
        }
        assert!(pose.pos[J_R_HAND].z < initial.z);
        assert!(pose.pos[J_R_HAND + 1].y >= 0.74);
        assert!(pose.dq[J_R_HAND].angle_between(Quat::IDENTITY) < 1e-5);
        assert_eq!(rich.set_down, [0., 0.812, 0.5]);
        rich.activity_hint = NpcActivityHint::StandUp;
        let before = pose.clone();
        support.step(&request(&actor, &rich), &lib, &mesh, &bind, &mut pose, 1. / 60.);
        assert_eq!(pose.pos, before.pos);
        assert_eq!(pose.dq, before.dq);
        support.prune(1.);
        support.prune(5.);
        assert!(support.seats.is_empty());
        support.reset();
        assert!(support.arms.is_empty());
    }
}
