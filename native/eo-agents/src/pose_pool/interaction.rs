//! Object constraints on the final live pose. The simulation chooses the
//! target and owns the object. Only visible slots carry an IK history.
use super::actor_retarget::ActorRest;
use super::carry;
use super::{
    BipPose, HandSocketWorld, J_JAW, J_L_CALF, J_L_CLAV, J_L_FARM, J_L_FINGER0, J_L_FINGER1, J_L_FINGER4,
    J_L_FOOT, J_L_HAND, J_L_THIGH, J_L_UARM, J_PELVIS, J_R_CALF, J_R_CLAV, J_R_FARM, J_R_FINGER0,
    J_R_FINGER1, J_R_FINGER4, J_R_FOOT, J_R_HAND, J_R_THIGH, J_R_UARM, J_SPINE1, J_SPINE2, JOINT_PARENT,
    LIVE_POSE_JOINTS, LiveHeroRequest, apply_grip_fingers, mask_left_arm, mask_right_arm,
    orient_hand_frame, solve_two_bone_ik,
};
use crate::hero_locomotion::{HeroLocoInput, HeroLocomotionController};
use crate::library::Library;
use crate::npc_live_motion::{NpcPoseTelemetry, track_spring_f32, track_spring_vec3};
use crate::props::{GripContact, grip_centre};
use eo_sim::interaction::{
    CHAIR_TRAVEL_M, HandAction, HandTarget, InteractionPose, SeatSupport, SeatTarget, Use,
    belonging,
};
use eo_sim::output::HeldPropKind;
use glam::{Quat, Vec3};

/// Measurements from the emitted pose in world metres, before any subsequent
/// displacement of the whole agent by the player's collision system.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct InteractionDiagnostics {
    pub citizen_id: u32,
    pub agent_index: u32,
    pub object_id: Option<u64>,
    /// The index tip for a press, the centre of the grip for a grasp.
    pub hand_world: Option<[f32; 3]>,
    pub target_world: Option<[f32; 3]>,
    pub hand_error_m: Option<f32>,
    /// The cup's actual emitted centre, distinct from its requested target.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object_world: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grip_error_m: Option<f32>,
    pub hand_weight: f32,
    /// Independent held contact while the primary hand operates a fixture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub carry: Option<HandDiagnostics>,
    pub seat_error_m: Option<f32>,
    pub seat_weight: f32,
    pub chair_key: Option<u64>,
    pub chair_offset_m: f32,
    pub support_height_m: Option<f32>,
    /// Distance of the planted midsole from the footrest ring in plan.
    pub foot_support_miss_m: Option<f32>,
    /// Largest horizontal displacement of a planted foot since touchdown.
    pub foot_slide_m: f32,
    pub sole_error_m: f32,
    /// Intersection depth of the finger segments with the contact primitive.
    pub penetration_m: f32,
    /// Largest parent-relative rotation change since the last published pose.
    pub max_joint_delta_rad: f32,
    pub max_joint_index: usize,
    pub max_leg_delta_rad: f32,
    pub matched_motion: bool,
    /// Left and right, measured after IK and before app-level root correction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub walking_feet: Option<[WalkingFootDiagnostics; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gait: Option<WalkingGait>,
    /// A fixed world contact uses the drawn pose as its collision proxy.
    #[serde(skip)]
    pub fixed_contact: bool,
    /// A prop in a hand follows the final root correction. A cup on a table stays put.
    #[serde(skip)]
    pub object_attached: bool,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct WalkingGait {
    pub clip: u16,
    pub frame: f32,
    pub playrate: f32,
    pub stride_warp: f32,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct WalkingFootDiagnostics {
    pub planted: bool,
    /// Heel and forefoot material points. False for rigs with only bind data.
    pub measured_skin: bool,
    pub heel_world: [f32; 3],
    pub toe_world: [f32; 3],
    pub clearance_m: [f32; 2],
    /// Largest XZ travel of either mark within 15 mm of its floor in both
    /// samples, independently of the lock. None means no comparable pair.
    pub near_ground_slide_m: Option<f32>,
    pub planted_slide_m: Option<f32>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct HandDiagnostics {
    pub object_id: u64,
    pub hand_world: [f32; 3],
    pub target_world: [f32; 3],
    pub hand_error_m: f32,
    pub object_world: Option<[f32; 3]>,
    pub grip_error_m: Option<f32>,
    pub hand_weight: f32,
    pub penetration_m: f32,
}

/// Scene contacts, like set_down, carry region-relative XZ and absolute Y.
impl InteractionDiagnostics {
    /// Apply the same world-space displacement the app gave the body and its held props.
    /// A fixture's requested contact is independent of the final skin position.
    pub fn translate_actor(&mut self, delta: Vec3) {
        if delta == Vec3::ZERO {
            return;
        }
        let translate = |p: &mut [f32; 3]| {
            *p = (Vec3::from(*p) + delta).to_array();
        };
        let distance = |a: [f32; 3], b: [f32; 3]| Vec3::from(a).distance(Vec3::from(b));
        if let Some(feet) = &mut self.walking_feet {
            for foot in feet {
                translate(&mut foot.heel_world);
                translate(&mut foot.toe_world);
            }
        }
        if let Some(hand) = &mut self.hand_world {
            translate(hand);
            self.hand_error_m = self.target_world.map(|target| distance(*hand, target));
            if let Some(center) = &mut self.object_world {
                if self.object_attached {
                    translate(center);
                }
                self.grip_error_m = Some(distance(*hand, *center));
            }
        }
        if let Some(other) = &mut self.carry {
            translate(&mut other.hand_world);
            other.hand_error_m = distance(other.hand_world, other.target_world);
            if let Some(center) = &mut other.object_world {
                translate(center);
                other.grip_error_m = Some(distance(other.hand_world, *center));
            }
        }
    }
}

#[test]
fn final_root_correction_moves_both_hands_but_leaves_a_supported_cup_in_place() {
    let mut report = InteractionDiagnostics {
        hand_world: Some([1., 2., 3.]),
        target_world: Some([1., 2., 3.]),
        object_world: Some([1., 2., 3.]),
        object_attached: false,
        carry: Some(HandDiagnostics {
            object_id: 77,
            hand_world: [2., 1., 3.],
            target_world: [2., 1., 3.],
            hand_error_m: 0.,
            object_world: Some([2., 1., 3.]),
            grip_error_m: Some(0.),
            hand_weight: 1.,
            penetration_m: 0.,
        }),
        ..Default::default()
    };
    report.translate_actor(0.125 * Vec3::X);
    assert_eq!(report.hand_world, Some([1.125, 2., 3.]));
    assert_eq!(report.object_world, Some([1., 2., 3.]));
    assert_eq!(report.hand_error_m, Some(0.125));
    assert_eq!(report.grip_error_m, Some(0.125));
    let other = report.carry.unwrap();
    assert_eq!(other.hand_world, [2.125, 1., 3.]);
    assert_eq!(other.object_world, Some(other.hand_world));
    assert_eq!(other.hand_error_m, 0.125);
    assert_eq!(other.grip_error_m, Some(0.));
    report.object_attached = true;
    report.translate_actor(0.125 * Vec3::Z);
    assert_eq!(report.object_world, Some([1., 2., 3.125]));
    assert_eq!(report.grip_error_m, Some(0.125));
}

pub(crate) fn world_point(region: [f64; 2], point: [f32; 3]) -> Vec3 {
    Vec3::new(
        (region[0] + f64::from(point[0])) as f32,
        point[1],
        (region[1] + f64::from(point[2])) as f32,
    )
}

#[derive(Clone, Copy, Debug, Default)]
struct Blend {
    value: f32,
    velocity: f32,
}

impl Blend {
    fn update(&mut self, goal: f32, half_life: f32, dt: f32) {
        let goal = if goal.is_finite() {
            goal.clamp(0., 1.)
        } else {
            0.
        };
        track_spring_f32(&mut self.value, &mut self.velocity, goal, half_life, dt);
        self.value = self.value.clamp(0., 1.);
        if (self.value - goal).abs() < 0.001 && self.velocity.abs() < 0.02 {
            self.value = goal;
            self.velocity = 0.;
        }
    }
}

/// An incoming phone is still in the pocket until the palm reaches it.
/// The same grip persists on the return after simulation clears ownership.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PocketPhone {
    progress: f32,
    pub(super) contact: Option<GripContact>,
}

#[derive(Clone, Debug)]
struct HandState {
    target: HandTarget,
    desired_world: Vec3,
    attached: HeldPropKind,
    phone: Option<PocketPhone>,
    cup: bool,
    cup_up: Vec3,
    blend: Blend,
    closure: Blend,
    /// Fraction of the load shifted to the outside fingers during a grasp.
    bag_hook: Blend,
    sip: Blend,
    press: Blend,
    point: Vec3,
    velocity: Vec3,
    /// World-space origin of a pickup and the fraction already carried.
    pickup: Option<Vec3>,
    lifting: f32,
    palm: Vec3,
    fingers: Vec3,
}

/// Accepted travel for chairs whose motion would enter the player.
/// Copied with the camera snapshot, without sharing the physics world with the worker.
#[derive(Clone, Copy, Debug)]
pub struct ChairStops {
    entries: [(u64, f32); crate::HERO_MAX_SLOTS],
    count: usize,
}

impl Default for ChairStops {
    fn default() -> Self {
        Self { entries: [(0, 0.); crate::HERO_MAX_SLOTS], count: 0 }
    }
}

impl ChairStops {
    pub fn record(&mut self, key: u64, offset_m: f32) {
        if let Some(entry) = self.entries.get_mut(self.count) {
            *entry = (key, offset_m);
            self.count += 1;
        }
    }

    pub fn offset(&self, key: u64) -> Option<f32> {
        self.entries[..self.count].iter().find(|entry| entry.0 == key).map(|entry| entry.1)
    }
}

#[derive(Clone, Debug)]
struct SeatState {
    target: SeatTarget,
    desired_world: Vec3,
    blend: Blend,
    feet: [Vec3; 2],
    stopped_at_m: Option<f32>,
}

impl SeatState {
    fn offset_m(&self) -> f32 {
        let w = self.blend.value;
        if matches!(self.target.support, SeatSupport::Chair(_)) {
            self.stopped_at_m.unwrap_or(CHAIR_TRAVEL_M * (4. * w * (1. - w)))
        } else {
            0.
        }
    }

    fn contact_world(&self) -> Vec3 {
        let facing = Quat::from_rotation_y(self.target.yaw);
        self.desired_world - facing * Vec3::Z * self.offset_m()
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct InteractionState {
    hands: [Option<HandState>; 2],
    seat: Option<SeatState>,
    matcher: Option<Box<HeroLocomotionController>>,
    prev_dq: Option<[Quat; LIVE_POSE_JOINTS]>,
    foot_anchors: [Option<Vec3>; 2],
    last_feet: Option<[Vec3; 2]>,
    previous_shoes: Option<[WalkingFootDiagnostics; 2]>,
    pub(super) treads: Option<[super::actor_retarget::SoleMarks; 2]>,
    gait: Option<WalkingGait>,
    /// Last emitted item centre, kept across a change of ownership.
    cup_world: Option<Vec3>,
    cup_object: Option<u64>,
    cup_surface: Option<Vec3>,
    placement_velocity: Vec3,
    matched_motion: bool,
    fatigue: Blend,
    age: Blend,
    sociability: Blend,
}

#[derive(Clone, Copy)]
struct Body {
    origin: Vec3,
    rotation: Quat,
    scale: f32,
}

impl Body {
    fn world(self, local: Vec3) -> Vec3 {
        self.origin + self.rotation * (local * self.scale)
    }

    fn local(self, world: Vec3) -> Vec3 {
        self.rotation.inverse() * (world - self.origin) / self.scale
    }

    fn sole_y(self, pose: &BipPose, foot: usize, rest: &ActorRest) -> Option<f32> {
        let up = self.rotation.inverse() * Vec3::Y;
        rest.sole_height(pose, foot, up)
            .map(|low| self.origin.y + low * self.scale)
    }
}

const LEGS: [(usize, usize, usize, f32); 2] = [
    (J_L_THIGH, J_L_CALF, J_L_FOOT, 1.),
    (J_R_THIGH, J_R_CALF, J_R_FOOT, -1.),
];

impl InteractionState {
    pub(super) fn active(&self) -> bool {
        self.seat.is_some() || self.controls_hand() || self.cup_surface.is_some()
    }

    pub(super) fn placed_cup(&self) -> Option<Vec3> {
        self.cup_surface.and(self.cup_world)
    }

    /// The pose can own a handset while it is still in the pocket or
    /// while the simulation has already handed the hand back to locomotion.
    pub(super) fn phone(&self) -> Option<PocketPhone> {
        self.hands.iter().flatten().find_map(|h| h.phone)
    }

    pub(super) fn constrain_chair(&mut self, stops: &ChairStops) {
        if let Some(seat) = &mut self.seat {
            seat.stopped_at_m = match seat.target.support {
                SeatSupport::Chair(key) => stops.offset(key),
                _ => None,
            };
        }
    }

    pub(super) fn controls_hand(&self) -> bool {
        self.hands.iter().any(Option::is_some)
    }

    pub(super) fn update(
        &mut self,
        req: &LiveHeroRequest<'_>,
        input: Option<InteractionPose>,
        pose: &BipPose,
        dt: f32,
    ) {
        let body = Body {
            origin: Vec3::from(req.agent.pos),
            rotation: Quat::from_array(req.agent.rot).normalize(),
            scale: req.agent.scale.max(0.5),
        };
        if let Some(person) = input {
            let age = ((person.age_years - 45.) / 40.).clamp(0., 1.);
            self.age.update(age, 0.26, dt);
            self.fatigue.update(person.fatigue, 0.28, dt);
            self.sociability.update(person.sociability, 0.22, dt);
        } else {
            self.age.update(0., 0.26, dt);
            self.fatigue.update(0., 0.28, dt);
            self.sociability.update(0.5, 0.22, dt);
        }
        let held = req.rich.map_or(HeldPropKind::None, |r| r.held_prop);
        let surface = req
            .rich
            .filter(|r| r.held_prop != HeldPropKind::CoffeeCup)
            .map(|r| {
                // A worker can reach for a supported cup on behalf of its
                // owner. Key the pickup to the grasp on that same support,
                // rather than inventing a second cup owned by the worker.
                let id = input.and_then(|p| p.hand)
                    .filter(|hand| hand.action == HandAction::Grip && hand.point == r.set_down)
                    .map_or_else(|| belonging(r.citizen_id, Use::Carry), |hand| hand.object_id);
                (id, world_point(req.region_origin, r.set_down))
            })
            .filter(|(_, p)| p.is_finite());
        let primary = input.and_then(|p| p.hand);
        let carry = input.and_then(|p| p.carry);
        let bag = input.and_then(|p| p.bag).map(|bag| {
            let interior_y = req.rich.map_or(f32::NAN, |r| r.interior_y);
            bag.on_drawn_floor(interior_y, body.origin.y).hand
        });
        let item = carry.or(primary);
        let pickup = if held == HeldPropKind::CoffeeCup
            && self.cup_surface.is_some()
            && item.is_some_and(|h| Some(h.object_id) == self.cup_object)
        {
            self.cup_world
        } else {
            None
        };
        if let Some((id, point)) = surface {
            // A newly placed cup can still have a residual from the hand.
            // Keep that residual separate from an already smooth support.
            let mut centre = if self.cup_object == Some(id) {
                self.cup_world.unwrap_or(point)
            } else {
                self.placement_velocity = Vec3::ZERO;
                point
            };
            // A counter slide already sampled at the pose rate should
            // follow its support exactly. A larger step, such as a 10 Hz
            // publication, starts a spring track. Repeated samples must
            // keep draining that residual until the cup reaches the pad.
            let previous = self.cup_surface.filter(|_| self.cup_object == Some(id));
            if let Some(old) = previous {
                // The counter moves a cup at 0.8 m/s. Allow one millimetre
                // for world-space rounding when the region origin changes.
                let frame_travel = 0.8 * dt + 0.001;
                let travel = old.distance_squared(point);
                if travel > 0.5 * 0.5 || (centre == old && travel <= frame_travel * frame_travel) {
                    centre = point;
                    self.placement_velocity = Vec3::ZERO;
                } else {
                    centre.y += point.y - old.y;
                }
            }
            let response = if previous.is_some() { 0.083 } else { 0.15 };
            track_spring_vec3(
                &mut centre,
                &mut self.placement_velocity,
                point,
                response,
                dt,
            );
            if centre.y < point.y {
                centre.y = point.y;
                self.placement_velocity.y = 0.;
            }
            if centre.distance_squared(point) < 0.000001 {
                centre = point;
                self.placement_velocity = Vec3::ZERO;
            }
            self.cup_world = Some(centre);
            self.cup_object = Some(id);
        } else {
            self.placement_velocity = Vec3::ZERO;
            if held != HeldPropKind::CoffeeCup {
                self.cup_world = None;
                self.cup_object = None;
            }
        }
        self.cup_surface = surface.map(|(_, point)| point);

        let delay = 1. + self.fatigue.value * 0.25 + self.age.value * 0.20;
        let seat = input.and_then(|p| p.seat).filter(|s| {
            s.weight.is_finite()
                && s.yaw.is_finite()
                && world_point(req.region_origin, s.point).distance(body.origin) < 1.6 * body.scale
        });
        if let Some(target) = seat {
            let state = self.seat.get_or_insert_with(|| SeatState {
                target,
                stopped_at_m: None,
                desired_world: world_point(req.region_origin, target.point),
                blend: Blend {
                    value: if self.prev_dq.is_none() && target.weight >= 0.999 {
                        1.
                    } else {
                        0.
                    },
                    velocity: 0.,
                },
                feet: self
                    .last_feet
                    .unwrap_or_else(|| LEGS.map(|(_, _, foot, _)| body.world(pose.pos[foot]))),
            });
            state.target = target;
            state.desired_world = world_point(req.region_origin, target.point);
        }
        if let Some(s) = &mut self.seat {
            s.blend
                .update(seat.map_or(0., |v| v.weight), 0.29 * delay, dt);
            if s.blend.value <= 0.001 && seat.is_none_or(|t| t.weight <= 0.) {
                self.seat = None;
            }
        }

        let placed_cup = self.placed_cup();
        for (i, entry) in self.hands.iter_mut().enumerate() {
            let right = i == 1;
            let wanted = primary
                .filter(|h| h.left != right)
                .or_else(|| carry.filter(|h| h.left != right))
                .or_else(|| bag.filter(|h| h.left != right))
                .filter(|h| {
                    h.weight.is_finite()
                        && h.radius_m.is_finite()
                        && world_point(req.region_origin, h.point).distance(body.origin)
                            < 2.4 * body.scale
                });
            if let Some(target) = wanted {
                let holding =
                    item.is_some_and(|h| h.object_id == target.object_id && h.left == target.left);
                let desired_world = world_point(req.region_origin, target.point);
                let current = entry.get_or_insert_with(|| {
                    let socket = pose.hand_socket_world(body.origin, body.rotation, body.scale, right);
                    // A newly admitted carrier already has the cup in hand.
                    // Start on its live socket, including after a spectator cut.
                    // A visible pickup still follows the support and lift path.
                    let carrying = self.prev_dq.is_none()
                        && pickup.is_none()
                        && holding
                        && held == HeldPropKind::CoffeeCup
                        && target.action == HandAction::Carry
                        && target.weight >= 0.999;
                    let grip = Blend { value: if carrying { 1. } else { 0. }, velocity: 0. };
                    HandState {
                        target,
                        desired_world,
                        attached: HeldPropKind::None,
                        phone: None,
                        cup: false,
                        cup_up: Vec3::Y,
                        blend: grip,
                        closure: grip,
                        bag_hook: Blend::default(),
                        sip: Blend::default(),
                        press: Blend::default(),
                        point: if carrying { desired_world } else { socket.wrist },
                        velocity: Vec3::ZERO,
                        pickup: None,
                        lifting: 1.,
                        palm: socket.palm_normal,
                        fingers: socket.fingers,
                    }
                });
                if current.target.object_id != target.object_id {
                    current.pickup = None;
                    current.lifting = 1.;
                }
                if let Some(point) = pickup.filter(|_| holding) {
                    current.pickup = Some(point);
                    current.lifting = 0.;
                    current.velocity = Vec3::ZERO;
                }
                current.target = target;
                current.cup = (holding && held == HeldPropKind::CoffeeCup)
                    || (placed_cup.is_some() && self.cup_object == Some(target.object_id));
                current.attached = if holding
                    && matches!(
                        target.action,
                        HandAction::Grip | HandAction::Carry | HandAction::Drink
                    ) {
                    held
                } else {
                    HeldPropKind::None
                };
                if current.attached == HeldPropKind::Phone
                    && req.rich.is_some_and(|r| target.object_id == belonging(r.citizen_id, Use::Read))
                {
                    current.phone.get_or_insert_with(Default::default);
                } else {
                    current.phone = None;
                }
                current.desired_world = desired_world;
            }
            let Some(hand) = entry else { continue };
            let stowing = hand.phone.is_some_and(|p| p.contact.is_some())
                && held == HeldPropKind::None && wanted.is_none();
            if held != HeldPropKind::Phone && !stowing {
                hand.phone = None;
            }
            if let Some(phone) = &mut hand.phone {
                if phone.contact.is_some() {
                    let direction = if stowing { -1. } else { 1. };
                    phone.progress = (phone.progress + direction * dt / 0.30).clamp(0., 1.);
                }
            }
            let retaining = (input.is_some() || hand.phone.is_some())
                && hand.attached == held
                && matches!(held, HeldPropKind::CoffeeCup | HeldPropKind::Phone)
                && (item.is_none() || hand.phone.is_some() && wanted.is_none());
            if retaining {
                // An interrupted gesture relinquishes its target but not
                // the object. Relax into a carry, keeping the same hand.
                let side = if right { -1. } else { 1. };
                let rest = Vec3::new(side * 0.20, 0.42, 0.25) * body.scale;
                hand.desired_world = if let Some(support) = hand.pickup {
                    // A paused sip can resume on either side of the lift.
                    // Rest on the same surface and keep its return point.
                    support
                } else if let Some(seat) = &self.seat {
                    seat.desired_world + Quat::from_rotation_y(seat.target.yaw) * rest
                } else {
                    body.world(Vec3::new(side * 0.20, 1.05, 0.25))
                };
                hand.target.action = HandAction::Carry;
                hand.target.normal = Vec3::Y.to_array();
                hand.target.up = Vec3::Y.to_array();
            }
            let goal = wanted.map_or(if retaining || stowing { 1. } else { 0. }, |h| h.weight);
            let blend_time = if hand.phone.is_some() { 0.08 } else { 0.19 };
            hand.blend.update(goal, blend_time * delay, dt);
            if hand.blend.value <= 0.001 && goal <= 0. {
                *entry = None;
                continue;
            }
            let action = hand.target.action;
            let sharing = action == HandAction::Grip && bag.is_some_and(|item| {
                item.left == hand.target.left && item.action == HandAction::Carry
                    && item.object_id != hand.target.object_id
            });
            hand.bag_hook.update(if sharing { 1. } else { 0. }, 0.09 * delay, dt);
            let closing = matches!(
                action,
                HandAction::Grip | HandAction::Carry | HandAction::Drink
            );
            hand.closure
                .update(if closing { 1. } else { 0. }, 0.14 * delay, dt);
            let sip_phase = req
                .rich
                .filter(|_| action == HandAction::Drink)
                .map(|r| r.hint_progress)
                .filter(|u| u.is_finite())
                .map(|u| u.clamp(0., 1.));
            // A normalized one-shot drink starts at the supporting surface,
            // lifts to the lips, holds for a sip and returns to the same spot.
            let sip = sip_phase.map_or(if action == HandAction::Drink { 1. } else { 0. }, |u| {
                super::smoothstep(0.19, 0.41, u) * (1. - super::smoothstep(0.58, 0.81, u))
            });
            // Lower the drink into a pause rather than asking the forearm
            // to reverse as fast as it tracks small updates to a live sip.
            let resting_on_support = retaining && hand.pickup.is_some();
            let sip_time = if resting_on_support { 0.21 } else { 0.12 };
            hand.sip.update(sip, sip_time * delay, dt);
            hand.press.update(
                if action == HandAction::Press { 1. } else { 0. },
                0.12 * delay,
                dt,
            );
            let mut point = hand.desired_world;
            if !retaining && let Some(origin) = hand.pickup {
                let lift = sip_phase.map_or_else(
                    || (hand.lifting + dt / 0.38).min(1.),
                    |u| super::smoothstep(0.08, 0.24, u) * (1. - super::smoothstep(0.77, 0.94, u)),
                );
                hand.lifting = lift;
                point = origin.lerp(point, lift);
                if lift >= 1. && sip_phase.is_none() {
                    hand.pickup = None;
                }
            }
            if matches!(action, HandAction::Grip | HandAction::Release)
                && self.cup_object == Some(hand.target.object_id)
                && let Some(centre) = placed_cup
            {
                // The moving support and the grasp must agree on this frame.
                hand.point = centre;
                hand.velocity = Vec3::ZERO;
                continue;
            }
            // A resumed sip keeps its phase, but its wrist is back at
            // the table. Reacquire the lifted target before resuming the
            // fast closed-grip tracking used for small live movements.
            let radius = hand.target.radius_m.max(0.001);
            let reacquiring = action == HandAction::Drink
                && hand.pickup.is_some()
                && hand.point.distance_squared(point) > radius * radius;
            // A closed hand carrying a bag stays at full weight when its
            // target changes from the hip to a latch. Use the reach response
            // for that travel and blend back to fast tracking near contact.
            let transferring = hand.bag_hook.value > 0. && hand.bag_hook.value < 1.;
            let half_life = if resting_on_support {
                0.15 * delay
            } else if reacquiring || hand.blend.value <= 0.98 {
                0.12 * delay
            } else if transferring {
                let travel = super::smoothstep(radius, 0.22, hand.point.distance(point));
                0.035 + (0.18 * delay - 0.035) * travel
            } else {
                0.035
            };
            track_spring_vec3(&mut hand.point, &mut hand.velocity, point, half_life, dt);
            if action == HandAction::Sweep {
                // Follow a moving support contact directly once weight is on
                // the palm. A second position spring delays the stance.
                let w = ((hand.blend.value - 0.6) / 0.35).clamp(0., 1.);
                hand.point = hand.point.lerp(point, w);
                hand.velocity *= 1. - w;
            }
            // A carried item moves with the body. Preserve the wrist's
            // inertial response but keep its lag inside the closed grasp.
            if action == HandAction::Carry
                && hand.pickup.is_none()
                && hand.blend.value > 0.98
                && hand.attached == HeldPropKind::CoffeeCup
            {
                let lag = hand.point - point;
                if lag.length_squared() > radius * radius {
                    hand.point = point + lag.clamp_length_max(radius);
                    hand.velocity = Vec3::ZERO;
                }
            }
            // The final grip is attached to a moving object, not to the
            // previous frame's hand. Track the last few mm exactly.
            if hand.blend.value > 0.99 && hand.point.distance_squared(point) < 0.0001 {
                hand.point = point;
                hand.velocity = Vec3::ZERO;
            }
        }
    }

    /// During a seat transition the chair solver owns the feet, even after
    /// the incoming target disappears. Otherwise use the same material points
    /// as the final skin diagnostics, falling back to the two bind joints.
    pub(super) fn walking_soles(&self, bind: &[[f32; 3]]) -> Option<[super::actor_retarget::SoleMarks; 2]> {
        if self.seat.is_some() {
            return None;
        }
        Some(self.treads.unwrap_or_else(|| [J_L_FOOT, J_R_FOOT].map(|foot| [
            (Vec3::from(bind[foot]).with_y(0.), 0.),
            (Vec3::from(bind[foot + 1]).with_y(0.), 1.),
        ])))
    }

    /// The verified CMU/HOLD database is shared with the player. Keep the
    /// existing NPC clip above the hips, including its prop and talk layers.
    /// Without the optional database use the baked distance-matched gait.
    pub(super) fn locomotion(
        &mut self,
        req: &LiveHeroRequest<'_>,
        lib: &Library,
        pose: &mut BipPose,
        bind: &[[f32; 3]],
        time: f64,
        dt: f32,
        ground: &impl Fn(f64, f64) -> f64,
    ) -> Option<[bool; 2]> {
        self.matched_motion = false;
        self.gait = None;
        let rich = req.rich?;
        let speed = req.agent.speed.max(0.);
        let Some(assets) = lib.hero_locomotion.as_ref().filter(|a| {
            !a.db.search_frames.is_empty()
                && !a.db.clips.is_empty()
                && !a.db.poses.is_empty()
                && a.db.search_features.len() == a.db.search_frames.len()
                && a.db.meta.len() == a.db.poses.len()
                && a.bind.len() >= LIVE_POSE_JOINTS
        }) else {
            self.matcher = None;
            return None;
        };
        if self.seat.is_some() || speed < 0.12 && self.matcher.is_none() {
            self.matcher = None;
            return None;
        }
        let pos = Vec3::from(req.agent.pos);
        let forward = Quat::from_array(req.agent.rot) * Vec3::Z;
        let yaw = forward.x.atan2(forward.z);
        let [near, middle, far] = rich.behavior.future_offsets_xz;
        let look_yaw = (far.iter().all(|v| v.is_finite()) && far[0].hypot(far[1]) > 0.20)
            .then(|| far[0].atan2(far[1]));
        let accel_xz = (near.iter().chain(&middle).all(|v| v.is_finite())
            && near[0].hypot(near[1]) > 0.01)
            .then(|| {
                [
                    ((middle[0] - 2. * near[0]) / 0.04).clamp(-8., 8.),
                    ((middle[1] - 2. * near[1]) / 0.04).clamp(-8., 8.),
                ]
            });
        let input = HeroLocoInput {
            pos,
            yaw,
            speed,
            dt,
            time,
            look_yaw,
            accel_xz,
            scale: req.agent.scale.max(0.5),
            idle_pose: Some(crate::cmu_retarget::core_pose_from_bip(pose)),
            pelvis_y_scale: bind[J_PELVIS][1] / assets.bind[J_PELVIS][1].max(0.1),
            ..Default::default()
        };
        let floor = |x, z| {
            if rich.interior_y.is_finite() {
                f64::from(pos.y)
            } else {
                ground(x, z)
            }
        };
        let matcher = self.matcher.get_or_insert_with(Default::default);
        let (matched, motion) = matcher.sample_resident(
            &assets.db,
            bind,
            &input,
            &rich.behavior.future_offsets_xz,
            floor,
        );
        if !crate::npc_live_motion::is_pose_finite(&matched) {
            self.matcher = None;
            return None;
        }
        // Keep the history through a brief stop so the next start can
        // transition from the last pose instead of a fresh search.
        if motion.regime == crate::cmu_retarget::MotionRegime::Idle {
            return None;
        }
        let mut mask = [0.; LIVE_POSE_JOINTS];
        mask[J_PELVIS] = 1.;
        mask[J_L_THIGH..].fill(1.);
        let weight = super::smoothstep(0.08, 0.42, speed);
        pose.blend_masked(&matched, bind, &mask.map(|w| w * weight), weight);
        self.matched_motion = weight > 0.;
        self.gait = self.matched_motion.then_some(WalkingGait {
            clip: motion.clip_idx,
            frame: motion.frame,
            playrate: motion.playrate,
            stride_warp: motion.stride_warp,
        });
        // A toe-only push-off must be free to lift the heel. Do not pin
        // the ankle through this portion of the recorded swing.
        (weight >= 0.5).then_some([
            motion.l_locked && !motion.l_toe_locked,
            motion.r_locked && !motion.r_toe_locked,
        ])
    }

    pub(super) fn pose_body(
        &mut self,
        req: &LiveHeroRequest<'_>,
        pose: &mut BipPose,
        bind: &[[f32; 3]],
        rest: Option<&ActorRest>,
        ground: &impl Fn(f64, f64) -> f64,
    ) {
        let body = Body {
            origin: Vec3::from(req.agent.pos),
            rotation: Quat::from_array(req.agent.rot).normalize(),
            scale: req.agent.scale.max(0.5),
        };
        let fatigue = self.fatigue.value;
        let age = self.age.value;
        let attitude = req.rich.map_or(0., |r| {
            if r.valence.is_finite() {
                r.valence.clamp(-1., 1.)
            } else {
                0.
            }
        });
        let slump = 0.075 * fatigue + 0.055 * age - 0.025 * attitude;
        let sway = 0.025 * (self.sociability.value - 0.5);
        pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(slump));
        pose.rotate_subtree(J_SPINE2, Quat::from_rotation_z(sway));

        let Some(seat) = &self.seat else { return };
        let weight = seat.blend.value;
        let chair = seat.contact_world();
        let facing = Quat::from_rotation_y(seat.target.yaw);
        let hip = body.local(chair + Vec3::Y * hip_clearance(bind, body.scale));
        let goal = body.rotation.inverse() * facing;
        let into_seat = goal * pose.dq[J_PELVIS].inverse();
        pose.rotate_subtree(J_PELVIS, Quat::IDENTITY.slerp(into_seat, weight));
        // Transfer weight forward on the way down and on rising. The chair's
        // support and both shoe anchors absorb the translation, not the root.
        let transfer = 4. * weight * (1. - weight);
        let displacement = (hip - pose.pos[J_PELVIS]) * weight + goal * Vec3::Z * (0.06 * transfer);
        for joint in &mut pose.pos {
            *joint += displacement;
        }
        pose.rotate_subtree(
            J_SPINE1,
            Quat::from_rotation_x(0.18 * transfer + 0.065 * weight),
        );

        for (i, (thigh, calf, foot, side)) in LEGS.into_iter().enumerate() {
            let stride = Vec3::from(bind[thigh]).distance(Vec3::from(bind[calf]));
            let width = Vec3::from(bind[thigh]).x.abs();
            let mut foot_local = Vec3::new(side * (width + 0.018), 0., stride * 1.05) * body.scale;
            if let SeatSupport::Footrest { radius_m, .. } = seat.target.support {
                // Place the ball of each shoe over the inside of the ring,
                // using the rig's own ankle-to-toe length.
                let x = foot_local.x.clamp(-radius_m * 0.75, radius_m * 0.75);
                let z = (radius_m * radius_m - x * x).sqrt();
                foot_local = Vec3::new(x, 0., z) - midsole(bind, foot, body.scale);
            }
            // Only the pelvis follows a sliding chair. Both shoes plant
            // relative to the original floor or fixed footrest.
            let mut ankle = seat.desired_world + facing * foot_local;
            let ground_y = if let SeatSupport::Footrest { height_m, .. } = seat.target.support {
                height_m
            } else if req.rich.is_some_and(|r| r.interior_y.is_finite()) {
                body.origin.y
            } else {
                ground(f64::from(ankle.x), f64::from(ankle.z)) as f32
            };
            ankle.y = ground_y + bind[foot][1] * body.scale;
            // Keep one shoe planted throughout the transfer. The other
            // moves in a short swing arc, with zero velocity at touchdown.
            let step = seat_step(i, weight);
            let mut support = seat.feet[i].lerp(ankle, step);
            support.y += 0.06 * body.scale * (4. * step * (1. - step));
            let target = body.local(support);
            let pole = goal * Vec3::new(0.12 * side, 0.22, 1.);
            solve_two_bone_ik(pose, thigh, calf, foot, target, pole);
            let foot_delta = goal * pose.dq[foot].inverse();
            pose.rotate_subtree(foot, Quat::IDENTITY.slerp(foot_delta, weight));
            // The preceding ankle turn can lower a fitted toe below the
            // floor. Measure the actual shoe and correct the leg, keeping
            // its final ankle and toe orientations and both bone lengths.
            if let Some(low) = rest.and_then(|r| body.sole_y(pose, foot, r)) {
                let target_sole = support.y - bind[foot][1] * body.scale;
                let lift = (target_sole - low) * step;
                if lift.abs() > 0.00001 {
                    let rotation = pose.dq[foot];
                    let corrected =
                        pose.pos[foot] + body.rotation.inverse() * Vec3::Y * (lift / body.scale);
                    solve_two_bone_ik(pose, thigh, calf, foot, corrected, pole);
                    pose.rotate_subtree(foot, rotation * pose.dq[foot].inverse());
                }
            }
        }
    }

    /// Independent arm constraints run after contact clearance, before
    /// socket emission. An interrupted hand eases back into the base clip.
    /// A short, rigid handle can hang from the two outside fingers while
    /// the thumb and index finger take a second grip. Sample the final
    /// knuckles after IK and the angular speed limit, including on release.
    pub(super) fn bag_hook(
        &self,
        req: &LiveHeroRequest<'_>,
        pose: &BipPose,
    ) -> Option<(Vec3, Quat)> {
        let bag = req.rich?.interaction?.bag?;
        let right = !bag.hand.left;
        let weight = self.hands[usize::from(right)].as_ref()?.bag_hook.value;
        if weight <= 0. {
            return None;
        }
        let body = Body {
            origin: Vec3::from(req.agent.pos),
            rotation: Quat::from_array(req.agent.rot).normalize(),
            scale: req.agent.scale.max(0.5),
        };
        let socket = pose.hand_socket_world(body.origin, body.rotation, body.scale, right);
        let pinky = if right { J_R_FINGER4 } else { J_L_FINGER4 };
        let knuckles = body.world((pose.pos[pinky - 2] + pose.pos[pinky + 1]) * 0.5);
        let hooked = knuckles + (socket.palm_normal - socket.lateral) * (0.012 * body.scale);
        let palm = grip_centre(socket, body.scale, bag.hand.radius_m);
        // The handle follows the solved fingers. The load swings across
        // the body with the transfer, so a wrist roll does not turn the
        // whole case a second time on release.
        let turn = if right { -weight } else { weight };
        let rotation = Quat::from_rotation_x(0.60 * turn)
            * Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 * turn);
        Some((palm.lerp(hooked, weight), rotation))
    }

    pub(super) fn pose_hands(
        &mut self,
        req: &LiveHeroRequest<'_>,
        pose: &mut BipPose,
        bind: &[[f32; 3]],
        dt: f32,
    ) -> Option<GripContact> {
        let body = Body {
            origin: Vec3::from(req.agent.pos),
            rotation: Quat::from_array(req.agent.rot).normalize(),
            scale: req.agent.scale.max(0.5),
        };
        let held = req.rich.map_or(HeldPropKind::None, |r| r.held_prop);
        let mut grip = None;
        let input = req.rich.and_then(|r| r.interaction);
        let item = input.and_then(|p| p.carry.or(p.hand));
        let two_hands = self.hands.iter().all(Option::is_some);
        for (i, state) in self.hands.iter_mut().enumerate() {
            let Some(hand) = state else { continue };
            let right = i == 1;
            let mut solved = pose.clone();
            let (target, rotation) = hand.goal(body, &solved);
            hand.cup_up = rotation * Vec3::Y;
            // The first arm may lean the torso. The second arm must leave
            // that shared chain untouched, even as a contact fades out.
            let lean = !right || !two_hands;
            solve_hand(&mut solved, bind, body, hand, target, right, lean, dt);
            let mut mask = if right {
                mask_right_arm()
            } else {
                mask_left_arm()
            };
            // The clavicle and thorax contribute to a long reach, while the
            // other arm and head retain the actor's own gestures.
            mask[J_SPINE1] = if lean { 1. } else { 0. };
            mask[J_SPINE2] = mask[J_SPINE1];
            let weight = hand.blend.value;
            pose.blend_masked(&solved, bind, &mask.map(|w| w * weight), 0.);
            if let Some(previous) = &self.prev_dq {
                limit_contact_rotation(pose, bind, previous, &mask, dt);
            }
            if let Some(phone) = hand.phone {
                let socket = pose.hand_socket_world(body.origin, body.rotation, body.scale, right);
                let rotation = phone_frame(socket);
                let position = phone_centre(pose, body, right, socket, rotation);
                let at_pocket = position.distance(hand.pocket(body, pose)) < 0.085;
                let visible = phone.contact.is_some() || at_pocket;
                let returning = held != HeldPropKind::Phone;
                if returning && phone.progress <= 0. && at_pocket {
                    hand.phone = None;
                    hand.attached = HeldPropKind::None;
                } else if let Some(phone) = &mut hand.phone {
                    phone.contact = visible.then_some(GripContact {
                        kind: HeldPropKind::Phone,
                        position,
                        handoff: None,
                        transition_settled: phone.progress >= 1.,
                        transition_candidate: None,
                        object_frame: Some((right, rotation)),
                    });
                    if !returning {
                        grip = phone.contact;
                    }
                }
                continue;
            }
            let attached = matches!(
                held,
                HeldPropKind::CoffeeCup
                    | HeldPropKind::Briefcase
                    | HeldPropKind::GroceryBag
            ) && hand.attached == held
                && input.is_some()
                && item.is_none_or(|t| t.left != right);
            if attached {
                let mut position = hand_contact(pose, body, right, hand);
                if held == HeldPropKind::CoffeeCup {
                    if let Some(origin) = hand.pickup {
                        // The table supports the cup until the hand closes.
                        position = origin.lerp(position, super::smoothstep(0., 0.22, hand.lifting));
                    }
                    self.cup_world = Some(position);
                    self.cup_object = Some(hand.target.object_id);
                    clear_cup(pose, bind, body, right, position, hand.cup_up);
                }
                grip = Some(GripContact {
                    kind: held,
                    position,
                    handoff: None,
                    transition_settled: weight > 0.99,
                    transition_candidate: None,
                    object_frame: Some((right, rotation)),
                });
            } else if hand.cup
                && self.cup_object == Some(hand.target.object_id)
                && let Some(centre) = self.cup_surface.and(self.cup_world)
            {
                // The recipient must approach the cup on the counter,
                // including while the hand is still opening or releasing.
                hand.cup_up = Vec3::Y;
                clear_cup(pose, bind, body, right, centre, hand.cup_up);
            }
        }
        grip
    }

    pub(super) fn measure(
        &mut self,
        req: &LiveHeroRequest<'_>,
        pose: &BipPose,
        bind: &[[f32; 3]],
        telemetry: Option<NpcPoseTelemetry>,
        rest: Option<&ActorRest>,
        ground: &impl Fn(f64, f64) -> f64,
    ) -> InteractionDiagnostics {
        let body = Body {
            origin: Vec3::from(req.agent.pos),
            rotation: Quat::from_array(req.agent.rot).normalize(),
            scale: req.agent.scale.max(0.5),
        };
        let mut report = InteractionDiagnostics {
            citizen_id: req.rich.map_or(eo_sim::output::ID_NONE, |r| r.citizen_id),
            agent_index: req.agent_index,
            matched_motion: self.matched_motion,
            gait: self.gait,
            fixed_contact: self.seat.is_some(),
            ..Default::default()
        };
        if let Some(seat) = &self.seat {
            report.seat_weight = seat.blend.value;
            let contact =
                body.world(pose.pos[J_PELVIS]) - Vec3::Y * hip_clearance(bind, body.scale);
            report.seat_error_m = Some(contact.distance(seat.contact_world()));
            if let SeatSupport::Chair(key) = seat.target.support {
                report.chair_key = Some(key);
                report.chair_offset_m = seat.offset_m();
            }
        }
        let input = req.rich.and_then(|r| r.interaction);
        let active_hand = input
            .and_then(|p| p.hand)
            .and_then(|h| self.hands[usize::from(!h.left)].as_ref())
            .or_else(|| {
                self.hands
                    .iter()
                    .flatten()
                    .max_by(|a, b| a.blend.value.total_cmp(&b.blend.value))
            });
        let measure = |hand: &HandState| {
            let right = !hand.target.left;
            let (goal, rotation) = hand.goal(body, pose);
            let target = if hand.target.action == HandAction::Drink
                || hand.pickup.is_some() || hand.phone.is_some()
            {
                goal
            } else {
                hand.desired_world
            };
            let actual = hand_contact(pose, body, right, hand);
            let cup = self.cup_world.filter(|_| {
                hand.cup
                    && self.cup_object == Some(hand.target.object_id)
                    && (self.cup_surface.is_some()
                        || req
                            .rich
                            .is_some_and(|r| r.held_prop == HeldPropKind::CoffeeCup))
            });
            let phone = hand.phone.and_then(|p| p.contact);
            let penetration_m = if let Some(contact) = phone {
                let inverse = contact.object_frame.map_or(rotation, |(_, q)| q).inverse();
                phone_pads(pose, body, right).fold(0.0f32, |depth, (point, pad)| {
                    let local = inverse * (point - contact.position);
                    depth.max(pad - local.distance(local.clamp(PHONE_MIN, PHONE_MAX)))
                })
            } else if hand.phone.is_some() {
                0.
            } else if let Some(centre) = cup {
                let axis = body.rotation.inverse() * hand.cup_up;
                let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
                carry::cup_penetration(pose, bind, base, body.local(centre), axis, body.scale)
            } else {
                penetration(pose, body, hand, target, rotation * Vec3::Y)
            };
            HandDiagnostics {
                object_id: hand.target.object_id,
                hand_weight: hand.blend.value,
                hand_world: actual.to_array(),
                target_world: target.to_array(),
                hand_error_m: actual.distance(target),
                object_world: phone.map(|g| g.position).or(cup).map(|p| p.to_array()),
                grip_error_m: phone.map(|g| g.position).or(cup).map(|p| actual.distance(p)),
                penetration_m,
            }
        };
        if let Some(hand) = active_hand {
            let contact = measure(hand);
            report.object_id = Some(contact.object_id);
            report.hand_weight = contact.hand_weight;
            report.hand_world = Some(contact.hand_world);
            report.target_world = Some(contact.target_world);
            report.hand_error_m = Some(contact.hand_error_m);
            report.object_world = contact.object_world;
            report.object_attached = contact.object_world.is_some()
                && (self.cup_surface.is_none() || hand.phone.is_some());
            report.grip_error_m = contact.grip_error_m;
            report.penetration_m = contact.penetration_m;
            // A moving door leaf stays in world space while its user walks.
            // Once the grip is withdrawn, the fading arm must no longer
            // prevent physical movement of the body.
            let latch = hand.target.action == HandAction::Grip
                && eo_sim::interaction::is_door_handle(hand.target.object_id);
            let gripping_latch = latch && input.and_then(|p| p.hand).is_some_and(|target| {
                target.action == HandAction::Grip
                    && target.object_id == hand.target.object_id
                    && target.weight > 0.
            });
            let at_station = !latch && !report.object_attached && req.agent.speed < 0.10
                && matches!(
                    hand.target.action,
                    HandAction::Grip
                        | HandAction::Press
                        | HandAction::Reach
                        | HandAction::Release
                        | HandAction::Sweep
                );
            report.fixed_contact |= hand.blend.value > 0.001 && (gripping_latch || at_station);
        }
        report.carry = input.and_then(|p| p.carry.or_else(|| p.bag.map(|b| b.hand))).and_then(|item| {
            self.hands[usize::from(!item.left)]
                .as_ref()
                .filter(|h| h.target.object_id == item.object_id)
                .map(measure)
        });
        let contacts = telemetry.map_or([false; 2], |t| [t.l_contact, t.r_contact]);
        if self.seat.is_none() && telemetry.is_some() {
            report.walking_feet = Some(LEGS.map(|(_, _, foot, _)| {
                let side = usize::from(foot == J_R_FOOT);
                let marks = rest.and_then(|r| r.sole_marks(foot))
                    .or_else(|| self.treads.map(|treads| treads[side]));
                let points = marks.map(|m| super::actor_retarget::skin_marks(pose, bind, foot, m))
                    .unwrap_or_else(|| [foot, foot + 1].map(|j| {
                        pose.pos[j] + pose.dq[j] * Vec3::new(0., -bind[j][1], 0.)
                    }))
                    .map(|p| body.world(p));
                let clearance_m = points.map(|point| {
                    let floor = if req.rich.is_some_and(|r| r.interior_y.is_finite()) {
                        body.origin.y
                    } else {
                        ground(f64::from(point.x), f64::from(point.z)) as f32
                    };
                    point.y - floor
                });
                let mut near_ground_slide_m = None;
                if let Some(prev) = self.previous_shoes.map(|p| p[side]) {
                    let before = [prev.heel_world, prev.toe_world];
                    for mark in 0..2 {
                        if prev.clearance_m[mark].abs() <= 0.015 && clearance_m[mark].abs() <= 0.015
                        {
                            let delta = points[mark] - Vec3::from(before[mark]);
                            let slide = delta.x.hypot(delta.z);
                            near_ground_slide_m =
                                Some(near_ground_slide_m.unwrap_or(0.0f32).max(slide));
                        }
                    }
                }
                WalkingFootDiagnostics {
                    planted: contacts[side],
                    measured_skin: marks.is_some(),
                    heel_world: points[0].to_array(),
                    toe_world: points[1].to_array(),
                    clearance_m,
                    near_ground_slide_m,
                    ..Default::default()
                }
            }));
        }
        self.last_feet = Some(LEGS.map(|(_, _, foot, _)| body.world(pose.pos[foot])));
        for (i, (_, _, foot, _)) in LEGS.into_iter().enumerate() {
            let ankle = body.world(pose.pos[foot]);
            let planted = if self.seat.is_some() {
                let step = seat_step(i, report.seat_weight);
                step <= 0.001 || step >= 0.999
            } else {
                contacts[i]
            };
            if !planted {
                self.foot_anchors[i] = None;
                continue;
            }
            // A planted foot may roll from heel to toe. Follow the solver's
            // contact reference instead of counting that roll as a slide.
            let point = match (self.seat.is_none(), telemetry) {
                (true, Some(t)) => Vec3::from([t.l_foot_world, t.r_foot_world][i]),
                _ => ankle,
            };
            let anchor = *self.foot_anchors[i].get_or_insert(point);
            let slide = (point.x - anchor.x).hypot(point.z - anchor.z);
            if let Some(feet) = &mut report.walking_feet {
                feet[i].planted_slide_m = Some(slide);
            }
            report.foot_slide_m = report.foot_slide_m.max(slide);
            let ground_y = if let Some(seat) = &self.seat
                && let SeatSupport::Footrest { height_m, radius_m } = seat.target.support
            {
                if seat_step(i, report.seat_weight) >= 0.999 {
                    let sole =
                        ankle + body.rotation * pose.dq[foot] * midsole(bind, foot, body.scale);
                    let radial =
                        (sole.x - seat.desired_world.x).hypot(sole.z - seat.desired_world.z);
                    let error = (radial - radius_m).abs();
                    report.foot_support_miss_m =
                        Some(report.foot_support_miss_m.unwrap_or(0.).max(error));
                    report.support_height_m = Some(height_m);
                    height_m
                } else {
                    seat.feet[i].y - bind[foot][1] * body.scale
                }
            } else if req.rich.is_some_and(|r| r.interior_y.is_finite()) {
                body.origin.y
            } else {
                ground(f64::from(ankle.x), f64::from(ankle.z)) as f32
            };
            let sole_y = rest
                .and_then(|r| body.sole_y(pose, foot, r))
                .unwrap_or(ankle.y - bind[foot][1] * body.scale);
            report.sole_error_m = report.sole_error_m.max((sole_y - ground_y).abs());
        }
        self.previous_shoes = report.walking_feet;
        if let Some(prev) = self.prev_dq.replace(pose.dq) {
            for (joint, parent) in JOINT_PARENT.iter().enumerate() {
                let before = parent.map_or(prev[joint], |p| prev[p].inverse() * prev[joint]);
                let after =
                    parent.map_or(pose.dq[joint], |p| pose.dq[p].inverse() * pose.dq[joint]);
                let delta = (before.inverse() * after).normalize();
                let angle = 2. * delta.w.abs().clamp(0., 1.).acos();
                if angle > report.max_joint_delta_rad {
                    report.max_joint_delta_rad = angle;
                    report.max_joint_index = joint;
                }
                if joint >= J_L_THIGH {
                    report.max_leg_delta_rad = report.max_leg_delta_rad.max(angle);
                }
            }
        }
        report
    }
}

/// A grasp can cross the antipodal branch of the wrist twist or the pole
/// of the elbow. Follow the previous published local rotations and share
/// the engine's angular speed limit. The unaffected joints keep their clips.
fn limit_contact_rotation(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    previous: &[Quat; LIVE_POSE_JOINTS],
    mask: &[f32; LIVE_POSE_JOINTS],
    dt: f32,
) {
    let step = crate::npc_live_motion::MAX_JOINT_VEL_DEG_S_GATE.to_radians() * dt;
    let mut residual = [0.; LIVE_POSE_JOINTS];
    let mut changed = false;
    for (joint, parent) in JOINT_PARENT.iter().enumerate() {
        if mask[joint] <= 0. {
            continue;
        }
        let Some(parent) = parent else { continue };
        let last = previous[*parent].inverse() * previous[joint];
        let next = pose.dq[*parent].inverse() * pose.dq[joint];
        let turn = (last.inverse() * next).normalize();
        let angle = 2. * turn.w.abs().clamp(0., 1.).acos();
        if angle > step {
            residual[joint] = 1. - step / angle;
            changed = true;
        }
    }
    if changed {
        let previous_pose = BipPose {
            dq: *previous,
            pos: pose.pos,
        };
        pose.blend_masked(&previous_pose, bind, &residual, 0.);
    }
}

fn midsole(bind: &[[f32; 3]], foot: usize, scale: f32) -> Vec3 {
    let mut offset = (Vec3::from(bind[foot + 1]) - Vec3::from(bind[foot])) * (0.5 * scale);
    offset.y = 0.;
    offset
}

fn seat_step(side: usize, weight: f32) -> f32 {
    if side == 0 {
        super::smoothstep(0.02, 0.48, weight)
    } else {
        super::smoothstep(0.48, 0.94, weight)
    }
}

pub(crate) fn hip_clearance(bind: &[[f32; 3]], scale: f32) -> f32 {
    // The hip joint lies above the contact patch by the thickness of
    // the upper leg. Scale it with the actor's measured thigh length.
    Vec3::from(bind[J_L_THIGH]).distance(Vec3::from(bind[J_L_CALF])) * 0.225 * scale
}

impl HandState {
    fn pocket(&self, body: Body, pose: &BipPose) -> Vec3 {
        // Measured relative to the moving pelvis, including the seat solver.
        let side = if self.target.left { 1. } else { -1. };
        body.world(pose.pos[J_PELVIS] + Vec3::new(side * 0.17, -0.02, 0.10))
    }

    fn goal(&self, body: Body, pose: &BipPose) -> (Vec3, Quat) {
        let forward = body.rotation * Vec3::Z;
        let yaw = Quat::from_rotation_y(forward.x.atan2(forward.z));
        if let Some(phone) = self.phone {
            let t = super::smoothstep(0., 1., phone.progress);
            let side = if self.target.left { -1. } else { 1. };
            let pocket = yaw * Quat::from_rotation_y(side * std::f32::consts::FRAC_PI_2);
            let read = yaw * Quat::from_rotation_y(std::f32::consts::PI) * Quat::from_rotation_x(-0.48);
            return (self.pocket(body, pose).lerp(self.point, t), pocket.slerp(read, t));
        }
        let up = Vec3::from(self.target.up).normalize_or(Vec3::Y);
        let upright = Quat::from_rotation_arc(Vec3::Y, up) * yaw;
        let sip = self.sip.value;
        let orientation = upright.slerp(yaw * Quat::from_rotation_x(-0.45), sip);
        if sip <= 0.001 {
            return (self.point, orientation);
        }
        let mouth = body.world(pose.pos[J_JAW] + pose.dq[J_JAW] * Vec3::new(0., 0.028, 0.035));
        // These are the sleeve-to-lid and lid radius of the native cup.
        // Match the near rim to the mouth so the cup never passes through it.
        let rim = orientation * Vec3::new(0., 0.075, -0.041);
        let edge = mouth - rim;
        (self.point.lerp(edge, sip), orientation)
    }
}

fn index_tip(pose: &BipPose, right: bool) -> Vec3 {
    let index = if right { J_R_FINGER1 } else { J_L_FINGER1 };
    let tip = pose.pos[index + 2];
    // Bip01 ends at the distal joint. The last phalanx extends beyond it.
    tip + (tip - pose.pos[index + 1]) * 0.78
}

/// An open hand is supported by its lowest pad. The point along the plane
/// follows the metacarpals, so the wrist does not jump when fingers trade load.
fn surface_contact(pose: &BipPose, body: Body, right: bool, normal: Vec3) -> Vec3 {
    let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
    let mut lowest = f32::INFINITY;
    let mut center = Vec3::ZERO;
    for finger in 0..5 {
        let j = base + 3 * finger;
        let end = pose.pos[j + 2];
        let tip = end + (end - pose.pos[j + 1]) * 0.78;
        for p in [pose.pos[j], pose.pos[j + 1], end, tip] {
            lowest = lowest.min(normal.dot(body.world(p)));
        }
        if finger != 0 {
            center += body.world(pose.pos[j]) * 0.25;
        }
    }
    center + normal * (lowest - normal.dot(center) - pad_depth(body))
}

fn pad_depth(body: Body) -> f32 {
    0.009 * body.scale
}

fn hand_contact(pose: &BipPose, body: Body, right: bool, state: &HandState) -> Vec3 {
    if state.target.action == HandAction::Sweep {
        let n = Vec3::from(state.target.normal).normalize_or(Vec3::Y);
        return surface_contact(pose, body, right, n);
    }
    let socket = pose.hand_socket_world(body.origin, body.rotation, body.scale, right);
    if state.cup {
        return cup_centre(pose, body, socket, right, state.cup_up);
    }
    if state.phone.is_some() {
        return phone_centre(pose, body, right, socket, phone_frame(socket));
    }
    // The second grip sits on the thumb side of the palm, clear of
    // the load on the ring and little fingers.
    let grip = grip_centre(socket, body.scale, state.target.radius_m)
        + socket.lateral * (0.045 * body.scale * state.bag_hook.value);
    grip.lerp(body.world(index_tip(pose, right)), state.press.value)
}

// Shipped handset bounds, including its raised camera and side buttons.
// The smaller procedural replacement is fully contained inside this envelope.
const PHONE_MIN: Vec3 = Vec3::new(-0.03655, -0.07343, -0.00770);
const PHONE_MAX: Vec3 = Vec3::new(0.03660, 0.07335, 0.00444);

fn phone_pads(pose: &BipPose, body: Body, right: bool) -> impl Iterator<Item = (Vec3, f32)> + '_ {
    let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
    (0..5).flat_map(move |digit| {
        let first = base + digit * 3;
        let pad = carry::digit_pad(digit) * body.scale;
        let tip = pose.pos[first + 2] + (pose.pos[first + 2] - pose.pos[first + 1]) * 0.78;
        [pose.pos[first], pose.pos[first + 1], pose.pos[first + 2], tip]
            .map(|p| (body.world(p), pad))
    })
}

/// Use the final post-limit palm frame, including any lag on the draw.
fn phone_frame(socket: HandSocketWorld) -> Quat {
    let y = socket.fingers;
    let z = socket.palm_normal;
    Quat::from_mat3(&glam::Mat3::from_cols(y.cross(z), y, z)).normalize()
}

/// Fit the back of the oriented handset to the palm and finger pads. Project
/// only pads within the actual rectangular footprint, not a circular grip.
fn phone_centre(
    pose: &BipPose, body: Body, right: bool, socket: HandSocketWorld, rotation: Quat,
) -> Vec3 {
    let anchor = socket.wrist + socket.fingers * (0.060 * body.scale);
    let inverse = rotation.inverse();
    let mut support = f32::NEG_INFINITY;
    for (point, pad) in phone_pads(pose, body, right) {
        let local = inverse * (point - anchor);
        let lateral = local - local.clamp(PHONE_MIN, PHONE_MAX);
        let gap_sq = lateral.x * lateral.x + lateral.y * lateral.y;
        if gap_sq <= pad * pad {
            support = support.max(local.z + (pad * pad - gap_sq).sqrt());
        }
    }
    // A flat palm still supports the handset between the fingers.
    let surface = if support.is_finite() { support } else { 0.012 * body.scale };
    anchor + rotation * Vec3::Z * (surface - PHONE_MIN.z)
}

/// The tallest knuckle, including the thumb, sets the supporting plane.
/// Keep the cup origin at the live palm, with its radius in world metres.
fn cup_centre(pose: &BipPose, body: Body, hand: HandSocketWorld, right: bool, axis: Vec3) -> Vec3 {
    let normal = (hand.palm_normal - axis * hand.palm_normal.dot(axis))
        .normalize_or(axis.any_orthonormal_vector());
    let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
    let anchor =
        hand.wrist + hand.fingers * (0.062 * body.scale) - hand.lateral * (0.020 * body.scale);
    let mut depth = 0.0f32;
    for digit in 0..5 {
        let knuckle = body.world(pose.pos[base + digit * 3]);
        depth = depth.max((knuckle - anchor).dot(normal) + carry::digit_pad(digit) * body.scale);
    }
    anchor + normal * (carry::CUP_RADIUS_M + depth + 0.001)
}

/// A free cup travels with the hand. A supported cup has an independent
/// origin. If the approach puts a knuckle inside it, move the arm first:
/// no rotation at the buried knuckle could clear that intersection.
fn clear_cup(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    body: Body,
    right: bool,
    centre: Vec3,
    axis: Vec3,
) {
    let (shoulder, elbow, wrist, base, side) = if right {
        (J_R_UARM, J_R_FARM, J_R_HAND, J_R_FINGER0, -1.)
    } else {
        (J_L_UARM, J_L_FARM, J_L_HAND, J_L_FINGER0, 1.)
    };
    let centre = body.local(centre);
    let axis = body.rotation.inverse() * axis;
    let delta = pose.pos[wrist] - centre;
    let outward = (delta - axis * delta.dot(axis)).normalize_or(axis.any_orthonormal_vector());
    let mut shift = 0.0f32;
    for digit in 0..5 {
        let root = pose.pos[base + digit * 3] - centre;
        let radial = root - axis * root.dot(axis);
        let radius = (carry::CUP_RADIUS_M + 0.001) / body.scale + carry::digit_pad(digit);
        if radial.length_squared() < radius * radius {
            let x = radial.dot(outward);
            let perpendicular = radial - outward * x;
            shift = shift.max(
                (radius * radius - perpendicular.length_squared())
                    .max(0.)
                    .sqrt()
                    - x,
            );
        }
    }
    if shift > 0. {
        let target = pose.pos[wrist] + outward * shift;
        let rotation = pose.dq[wrist];
        solve_two_bone_ik(
            pose,
            shoulder,
            elbow,
            wrist,
            target,
            Vec3::new(0.7 * side, -1., -0.25),
        );
        pose.rotate_subtree(wrist, rotation * pose.dq[wrist].inverse());
    }
    carry::wrap_cup(pose, bind, base, centre, axis, body.scale);
}


fn solve_hand(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    body: Body,
    state: &mut HandState,
    target: Vec3,
    right: bool,
    lean_torso: bool,
    dt: f32,
) {
    let (shoulder, elbow, wrist, index, side) = if right {
        (J_R_UARM, J_R_FARM, J_R_HAND, J_R_FINGER1, -1.)
    } else {
        (J_L_UARM, J_L_FARM, J_L_HAND, J_L_FINGER1, 1.)
    };
    let sign = -side;
    let axis = state.goal(body, pose).1 * Vec3::Y;
    let normal = Vec3::from(state.target.normal).normalize_or(body.rotation * Vec3::NEG_Z);
    let inward = body.rotation * Vec3::X * sign;
    // A horizontal support normal describes a table, not the direction
    // the palm should face. Resolve that ambiguity before tilting a cup,
    // so a tiny change in pitch cannot reverse the wrist direction.
    let up = Vec3::from(state.target.up).normalize_or(Vec3::Y);
    let approach = (-normal + up * normal.dot(up)).normalize_or(inward);
    let palm = (approach - axis * approach.dot(axis)).normalize_or(inward);
    let fingers = (sign * palm.cross(axis)).normalize_or(body.rotation * Vec3::Z);
    let press = state.press.value;
    let palm = palm.lerp(-axis, press).normalize_or(-axis);
    let fingers = fingers.lerp(-normal, press).normalize_or(-normal);
    let palm = (palm - fingers * palm.dot(fingers)).normalize_or(inward);
    let (palm, fingers) = if state.phone.is_some() {
        let orientation = state.goal(body, pose).1;
        (orientation * Vec3::Z, orientation * Vec3::Y)
    } else if state.target.action == HandAction::Sweep {
        let forward = body.rotation * Vec3::Z;
        let along = forward - normal * forward.dot(normal);
        (-normal, along.normalize_or(normal.any_orthonormal_vector()))
    } else {
        (palm, fingers)
    };
    let rate = 1. - (-dt / 0.055).exp();
    let frame = |f: Vec3, p: Vec3| {
        let lateral = f.cross(p).normalize_or(f.any_orthonormal_vector());
        Quat::from_mat3(&glam::Mat3::from_cols(f, lateral.cross(f), lateral)).normalize()
    };
    let current = frame(state.fingers, state.palm).slerp(frame(fingers, palm), rate);
    state.fingers = current * Vec3::X;
    state.palm = current * Vec3::Y;
    let f = body.rotation.inverse() * state.fingers;
    let p = body.rotation.inverse() * state.palm;

    orient_hand_frame(pose, right, f, p);
    apply_grip_fingers(
        pose,
        Some(bind),
        right,
        if state.phone.is_some() { state.closure.value * 0.28 } else { state.closure.value + press * 0.72 },
        state.phone.is_none(),
    );
    if state.target.action == HandAction::Sweep {
        // Extend the four long fingers along the support. Leave the
        // abducted thumb free and preserve the bind lengths throughout.
        for finger in 0..4 {
            let joint = index + 3 * finger;
            let spread = (1.5 - finger as f32) * 0.07 * sign;
            let along = (f + spread * f.cross(p)).normalize_or(f);
            for j in joint..joint + 2 {
                let a = (pose.pos[j + 1] - pose.pos[j]).normalize_or(f);
                pose.rotate_subtree(j, Quat::from_rotation_arc(a, along));
            }
        }
    }
    for j in index..index + 2 {
        let a = (pose.pos[j + 1] - pose.pos[j]).normalize_or(f);
        pose.rotate_subtree(
            j,
            Quat::IDENTITY.slerp(Quat::from_rotation_arc(a, f), press),
        );
    }
    let contact_offset = body.local(hand_contact(pose, body, right, state)) - pose.pos[wrist];
    let wrist_goal = body.local(target) - contact_offset;
    let length =
        pose.pos[shoulder].distance(pose.pos[elbow]) + pose.pos[elbow].distance(pose.pos[wrist]);
    let distance = wrist_goal.distance(pose.pos[shoulder]);
    // A sliding palm needs elbow travel in both directions along the
    // surface. Transfer reach to the shoulder before the elbow locks out.
    let (free_reach, bend_limit) = if state.target.action == HandAction::Sweep {
        (0.80, 0.36)
    } else {
        (0.88, 0.24)
    };
    if distance > free_reach * length {
        let toward = (wrist_goal - pose.pos[shoulder]).normalize_or(Vec3::Z);
        let turn = Vec3::Y.cross(toward);
        let lean = ((distance - free_reach * length) / 0.40).clamp(0., bend_limit);
        if lean_torso {
            pose.rotate_subtree(J_SPINE1, Quat::from_scaled_axis(turn * lean));
        }
        let clavicle = if right { J_R_CLAV } else { J_L_CLAV };
        let rest = (pose.pos[shoulder] - pose.pos[clavicle]).normalize_or(Vec3::X * side);
        let to_target = (wrist_goal - pose.pos[clavicle]).normalize_or(rest);
        let reach = Quat::from_rotation_arc(rest, to_target);
        pose.rotate_subtree(clavicle, Quat::IDENTITY.slerp(reach, lean));
    }
    let pole = Vec3::new(0.7 * side, -1., -0.25);
    solve_two_bone_ik(pose, shoulder, elbow, wrist, wrist_goal, pole);
    orient_hand_frame(pose, right, f, p);

    // Preserve each phalanx length while redirecting segments that
    // would cross the grip cylinder to its tangent. On a button the
    // index finger must remain straight and the other fingers curled.
    if state.cup {
        let centre = body.local(hand_contact(pose, body, right, state));
        let axis = body.rotation.inverse() * axis;
        let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
        carry::wrap_cup(pose, bind, base, centre, axis, body.scale);
    } else if state.phone.is_none() && state.closure.value > 0.001 {
        let centre = body.local(hand_contact(pose, body, right, state));
        let axis = body.rotation.inverse() * axis;
        let radius = state.target.radius_m.clamp(0.008, 0.12) / body.scale;
        let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
        for finger in 0..5 {
            for j in base + 3 * finger..base + 3 * finger + 2 {
                let offset = pose.pos[j] - centre;
                let radial = offset - axis * offset.dot(axis);
                let d = radial.length();
                let segment = pose.pos[j + 1] - pose.pos[j];
                let flat = segment - axis * segment.dot(axis);
                if d < 0.0001 || flat.length_squared() < 1e-9 {
                    continue;
                }
                let out = radial / d;
                let inward = -flat.dot(out) / flat.length();
                let limit = (1. - (radius / d).min(1.).powi(2)).sqrt();
                if inward > limit {
                    let tangent = (flat + out * flat.dot(-out)).normalize_or(axis.cross(out));
                    let direction = (tangent * (radius / d).min(1.) - out * limit) * flat.length()
                        + axis * segment.dot(axis);
                    let correction =
                        Quat::from_rotation_arc(segment.normalize(), direction.normalize());
                    let wrap = if finger >= 3 { 1. - state.bag_hook.value } else { 1. };
                    pose.rotate_subtree(j, Quat::IDENTITY.slerp(correction, state.closure.value * wrap));
                }
            }
        }
    }
}

fn penetration(pose: &BipPose, body: Body, hand: &HandState, centre: Vec3, axis: Vec3) -> f32 {
    let right = !hand.target.left;
    let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
    let mut depth = 0.0f32;
    let normal = Vec3::from(hand.target.normal).normalize_or(Vec3::NEG_Z);
    for finger in 0..5 {
        let j = base + 3 * finger;
        let last = pose.pos[j + 2];
        let tip = last + (last - pose.pos[j + 1]) * 0.78;
        let joints = [pose.pos[j], pose.pos[j + 1], last, tip].map(|p| body.world(p) - centre);
        if matches!(hand.target.action, HandAction::Press | HandAction::Sweep) {
            let pad = if hand.target.action == HandAction::Sweep {
                pad_depth(body)
            } else {
                0.
            };
            for point in joints {
                depth = depth.max(pad - normal.dot(point));
            }
        } else {
            let radius = hand.target.radius_m.clamp(0.008, 0.12);
            for segment in joints.windows(2) {
                let a = segment[0] - axis * segment[0].dot(axis);
                let b = segment[1] - axis * segment[1].dot(axis);
                let dir = b - a;
                let t = (-a.dot(dir) / dir.length_squared().max(1e-8)).clamp(0., 1.);
                depth = depth.max(radius - (a + dir * t).length());
            }
        }
    }
    depth
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuAgent;
    use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
    use crate::props::{LiveHands, emit_with_grip_receipt};
    use eo_sim::output::NpcRichState;

    #[test]
    fn npc_live_motion_object_contact_partner_gaze_yields_to_alerts() {
        use crate::npc_live_motion::{LiveMotionInput, LiveMotionState, step_npc_pose};

        let bind = canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let mut state = LiveMotionState::new(18);
        let partner = Vec3::new(14.2, 1.55, 8.6);
        let alert = Vec3::new(15.8, 1.55, 8.6);
        let mut rich = NpcRichState {
            interior_y: 0.,
            interaction: Some(InteractionPose {
                look_at: Some([0.25, 0.9, 0.34]),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut looking = [0.0f32; 3];
        for frame in 0..180 {
            let urgent = (60..120).contains(&frame);
            rich.behavior.alert_weight = if urgent { 1. } else { 0. };
            rich.behavior.alert_target = [0.8, 1.55, 1.6];
            let input = LiveMotionInput {
                citizen_key: 18,
                world_pos: Vec3::new(15., 0., 7.),
                region_origin: [15., 7.],
                rich: Some(&rich),
                conversation_partner_world: Some(partner),
                listening_engagement: 1.,
                time: frame as f64 / 60.,
                dt: 1. / 60.,
                ..Default::default()
            };
            let (pose, _) = step_npc_pose(&mut state, &base, &bind, &input, |_, _| 0.);
            let target = if urgent { alert } else { partner };
            assert!(state.gaze_world.unwrap().distance(target) < 0.0001);
            if frame % 60 == 59 {
                looking[frame / 60] = (pose.dq[super::super::J_HEAD] * Vec3::Z).x;
            }
        }
        assert!(
            looking[0] < -0.1 && looking[1] > 0.1 && looking[2] < -0.1,
            "{looking:?}"
        );
    }

    #[test]
    fn npc_live_motion_object_contact_seated_head_tracks_a_standing_partner() {
        use crate::npc_live_motion::{LiveMotionInput, LiveMotionState, step_npc_pose};

        let bind = canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let turn_towards_partner = |weight| {
            let mut motion = LiveMotionState::new(18);
            let rich = NpcRichState {
                interior_y: 0.,
                interaction: Some(InteractionPose {
                    seat: Some(SeatTarget {
                        point: [0., 0.455, 0.],
                        weight,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut elevation = 0.;
            let partner = Vec3::new(0., 1.62, 1.0);
            for frame in 0..120 {
                let input = LiveMotionInput {
                    citizen_key: 18,
                    rich: Some(&rich),
                    conversation_partner_world: Some(partner),
                    listening_engagement: 1.,
                    time: frame as f64 / 60.,
                    dt: 1. / 60.,
                    ..Default::default()
                };
                let (pose, _) = step_npc_pose(&mut motion, &base, &bind, &input, |_, _| 0.);
                if frame >= 60 {
                    elevation += (pose.dq[super::super::J_HEAD] * Vec3::Z).y / 60.;
                }
            }
            elevation
        };
        let standing = turn_towards_partner(0.);
        let seated = turn_towards_partner(1.);
        assert!(
            seated > standing + 0.12,
            "head elevation standing {standing}, seated {seated}"
        );
    }

    #[test]
    fn blocked_chair_uses_the_same_travel_for_pelvis_and_issued_move() {
        let bind = canonical_bip_bind();
        let actor = GpuAgent { scale: 1., rot: Quat::IDENTITY.to_array(), ..Default::default() };
        let rich = NpcRichState {
            interaction: Some(InteractionPose {
                seat: Some(SeatTarget {
                    point: [0., 0.46, 0.],
                    yaw: 0.,
                    weight: 0.5,
                    support: SeatSupport::Chair(12),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let req = LiveHeroRequest {
            citizen_key: 3,
            agent_index: 0,
            agent: &actor,
            rich: Some(&rich),
            region_origin: [0.; 2],
            dist_to_cam: 1.,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: 12.,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            dna: None,
            emit_strands: false,
            pose_override: None,
        };
        let mut state = InteractionState::default();
        state.update(&req, rich.interaction, &BipPose::bind(&bind), 1. / 60.);
        state.seat.as_mut().unwrap().blend.value = 0.5;
        let mut stops = ChairStops::default();
        stops.record(12, 0.03);
        let mut resolve = |stops: &ChairStops| {
            state.constrain_chair(stops);
            let mut pose = BipPose::bind(&bind);
            state.pose_body(&req, &mut pose, &bind, None, &|_, _| 0.);
            let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 0.);
            assert_eq!(report.chair_key, Some(12));
            (pose.pos[J_PELVIS], report.chair_offset_m)
        };
        let (held, offset) = resolve(&stops);
        assert_eq!(offset, 0.03);
        let (released, free) = resolve(&ChairStops::default());
        assert_eq!(free, CHAIR_TRAVEL_M);
        assert!((held.z - released.z - (free - offset) * 0.5).abs() < 1e-5);
    }

    #[test]
    fn npc_live_motion_object_contact_stool_and_loose_chair_support() {
        let bind = canonical_bip_bind();
        let base = Vec3::new(72., 5., -63.);
        let yaw = 1.17;
        let rotation = Quat::from_rotation_y(yaw);
        let ring = SeatSupport::Footrest {
            height_m: 5.295,
            radius_m: 0.241,
        };
        let loaded = SeatSupport::Footrest {
            height_m: 5.20,
            radius_m: 0.236,
        };
        for support in [ring, loaded, SeatSupport::Chair(101), SeatSupport::Fixed] {
            let mut state = InteractionState::default();
            let mut peak_offset = 0.0f32;
            let mut supported = 0;
            let mut peak_slide = 0.0f32;
            for frame in 0..540 {
                let weight =
                    (frame as f32 / 60.).min(1.) * (1. - (frame as f32 - 300.) / 60.).clamp(0., 1.);
                let stool = matches!(support, SeatSupport::Footrest { .. });
                let floor = base.y + if stool { weight * 0.295 } else { 0. };
                let seat = SeatTarget {
                    point: [0., base.y + if stool { 0.75 } else { 0.46 }, 0.],
                    yaw,
                    weight,
                    support,
                };
                let actor = GpuAgent {
                    pos: [base.x, floor, base.z],
                    rot: rotation.to_array(),
                    scale: 1.,
                    ..Default::default()
                };
                let rich = NpcRichState {
                    interior_y: floor,
                    interaction: Some(InteractionPose {
                        seat: Some(seat),
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                let req = LiveHeroRequest {
                    citizen_key: 3,
                    agent_index: 0,
                    agent: &actor,
                    rich: Some(&rich),
                    region_origin: [72., -63.],
                    dist_to_cam: 1.,
                    seated_wheel_local: None,
                    seated_steer_rad: 0.,
                    ev100: 12.,
                    cold_fog: 0.,
                    rain_wetness: 0.,
                    wind_world: Vec3::ZERO,
                    dna: None,
                    emit_strands: false,
                    pose_override: None,
                };
                let mut pose = BipPose::bind(&bind);
                state.update(&req, rich.interaction, &pose, 1. / 60.);
                state.pose_body(&req, &mut pose, &bind, None, &|_, _| 5.);
                let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 5.);
                peak_offset = peak_offset.max(report.chair_offset_m);
                peak_slide = peak_slide.max(report.foot_slide_m);
                if report.seat_weight < 0.999 {
                    continue;
                }
                supported += 1;
                assert!(report.seat_error_m.unwrap() < 0.002, "{report:?}");
                assert!(report.sole_error_m < 0.002, "{report:?}");
                for (_, _, foot, _) in LEGS {
                    let ankle = Vec3::from(actor.pos) + rotation * pose.pos[foot];
                    let tip = Vec3::from(actor.pos) + rotation * pose.pos[foot + 1];
                    let centre = (ankle + tip) * 0.5 - base;
                    let radius = centre.x.hypot(centre.z);
                    if support == loaded {
                        assert!((radius - 0.236).abs() < 0.002, "{centre:?}");
                        assert_eq!(report.support_height_m, Some(5.20));
                        assert!(report.foot_support_miss_m.unwrap() < 0.002, "{report:?}");
                    } else if stool {
                        assert!((radius - 0.241).abs() < 0.002, "{centre:?}");
                        assert_eq!(report.support_height_m, Some(5.295));
                        assert!(report.foot_support_miss_m.unwrap() < 0.002, "{report:?}");
                    } else {
                        assert!(radius > 0.4, "{centre:?}");
                        assert_eq!(report.foot_support_miss_m, None);
                    }
                }
            }
            assert!(supported > 30);
            if support == SeatSupport::Chair(101) {
                assert!((peak_offset - CHAIR_TRAVEL_M).abs() < 0.001);
                assert!(
                    peak_slide < 0.002,
                    "floor slip {peak_slide} m during sit and rise"
                );
            } else {
                assert_eq!(peak_offset, 0.);
            }
        }
    }

    #[test]
    fn npc_live_motion_unlocked_shoe_slip_is_measured_on_the_actual_tread() {
        let rest = ActorRest::with_test_shoes(0.);
        let pose = BipPose::bind(&rest.bind);
        let rich = NpcRichState {
            interior_y: 3.,
            interaction: Some(InteractionPose::default()),
            ..Default::default()
        };
        let mut state = InteractionState::default();
        let mut sample = |x: f32| {
            let actor = GpuAgent {
                pos: [x, 3., 0.],
                scale: 1.,
                rot: Quat::IDENTITY.to_array(),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 4,
                agent_index: 0,
                agent: &actor,
                rich: Some(&rich),
                region_origin: [0., 0.],
                dist_to_cam: 1.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            state.measure(
                &req,
                &pose,
                &rest.bind,
                Some(NpcPoseTelemetry::default()),
                Some(&rest),
                &|_, _| 3.,
            )
        };
        let first = sample(0.);
        let next = sample(0.04);
        assert_eq!(first.walking_feet.unwrap()[0].near_ground_slide_m, None);
        assert_eq!(next.foot_slide_m, 0.);
        for shoe in next.walking_feet.unwrap() {
            assert!(shoe.measured_skin && !shoe.planted);
            assert!(shoe.planted_slide_m.is_none());
            assert!((shoe.near_ground_slide_m.unwrap() - 0.04).abs() < 1e-5);
            assert_eq!(shoe.clearance_m, [0., 0.]);
            assert!((shoe.heel_world[2] + 0.07).abs() < 1e-5);
            assert!((shoe.toe_world[2] - 0.23).abs() < 1e-5);
        }
    }

    #[test]
    fn npc_live_motion_object_contact_fitted_seated_shoes_use_the_skinned_sole() {
        // The measured sole extends 3 cm below the ankle-height proxy.
        let rest = ActorRest::with_test_shoes(-0.03);
        let bind = &rest.bind;
        let yaw = 0.71;
        let rotation = Quat::from_rotation_y(yaw);
        let actor = GpuAgent {
            pos: [24., 3., 66.],
            scale: 1.06,
            rot: rotation.to_array(),
            ..Default::default()
        };
        let seat = SeatTarget {
            point: [0., 3.46, 0.],
            yaw,
            weight: 1.,
            ..Default::default()
        };
        let rich = NpcRichState {
            interior_y: 3.,
            interaction: Some(InteractionPose {
                seat: Some(seat),
                ..Default::default()
            }),
            ..Default::default()
        };
        let req = LiveHeroRequest {
            citizen_key: 4,
            agent_index: 0,
            agent: &actor,
            rich: Some(&rich),
            region_origin: [24., 66.],
            dist_to_cam: 1.,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: 12.,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            dna: None,
            emit_strands: false,
            pose_override: None,
        };
        let mut state = InteractionState::default();
        let mut pose = BipPose::bind(bind);
        state.update(&req, rich.interaction, &pose, 1. / 60.);
        state.pose_body(&req, &mut pose, bind, Some(&rest), &|_, _| 3.);
        let report = state.measure(&req, &pose, bind, None, Some(&rest), &|_, _| 3.);
        assert!(report.fixed_contact);
        assert!(report.sole_error_m < 0.001, "{report:?}");
        assert!(max_bone_length_drift_mm(&pose, bind) < 0.1);
        // Reconstruct the sole from the same skin rows the renderer uses,
        // including a fully toe-weighted vertex.
        let mut rows = Vec::new();
        pose.write_skin_rows(bind, &mut rows);
        for (_, _, foot, _) in LEGS {
            for (joint, z) in [(foot, -0.07), (foot + 1, 0.23)] {
                let p = glam::Vec4::new(bind[foot][0], -0.03, z, 1.);
                let value = |row| glam::Vec4::from_array(rows[3 * joint + row]).dot(p);
                let skinned = Vec3::new(value(0), value(1), value(2));
                let height = (rotation * skinned).y * actor.scale;
                assert!(height.abs() < 0.001, "joint {joint}: {height} m");
            }
        }
    }

    #[test]
    fn npc_live_motion_object_contact_seat_plant_and_table_handoff() {
        table_handoff(None);
    }

    #[test]
    fn npc_live_motion_object_contact_interrupted_sip_returns_to_its_support() {
        table_handoff(Some(250));
        table_handoff(Some(385));
        for frame in [106, 129, 176, 217, 281, 322, 361, 394] {
            table_handoff(Some(frame));
        }
    }

    #[test]
    fn npc_live_motion_object_contact_moving_latch_anchors_only_during_grip() {
        let bind = canonical_bip_bind();
        let mut state = InteractionState::default();
        let latch = eo_sim::interaction::fixture(7, u32::MAX);
        let cup = belonging(3, Use::Carry);
        let grip = HandTarget {
            point: [-0.18, 1.12, 0.38],
            normal: Vec3::NEG_Z.to_array(),
            up: Vec3::Y.to_array(),
            radius_m: 0.022,
            weight: 1.,
            action: HandAction::Grip,
            object_id: latch,
            ..Default::default()
        };
        let mut actor = GpuAgent {
            speed: 0.6,
            scale: 1.,
            rot: Quat::IDENTITY.to_array(),
            ..Default::default()
        };
        for (speed, target, held_prop, expected) in [
            (0.6, Some(grip), HeldPropKind::None, true),
            (0.6, None, HeldPropKind::None, false),
            (0.6, Some(HandTarget { object_id: cup, ..grip }), HeldPropKind::CoffeeCup, false),
            (0., Some(HandTarget { object_id: cup, ..grip }), HeldPropKind::CoffeeCup, false),
        ] {
            actor.speed = speed;
            let rich = NpcRichState {
                citizen_id: 3,
                held_prop,
                interaction: Some(InteractionPose { hand: target, ..Default::default() }),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 3,
                agent_index: 0,
                agent: &actor,
                rich: Some(&rich),
                region_origin: [0.; 2],
                dist_to_cam: 1.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, 1. / 60.);
            state.pose_hands(&req, &mut pose, &bind, 1. / 60.);
            let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 0.);
            assert!(report.hand_weight > 0.001, "the release must still be blending");
            assert_eq!(report.fixed_contact, expected, "{report:?}");
        }
    }

    #[test]
    fn npc_live_motion_object_contact_exterior_bag_tracks_floor_without_moving_the_latch() {
        use eo_sim::interaction::BagTarget;

        let bind = canonical_bip_bind();
        for (floor, interior_y) in [(10., f32::NAN), (1.5, f32::NAN), (10., 10.)] {
            let actor = GpuAgent {
                pos: [32., floor, -17.],
                rot: Quat::IDENTITY.to_array(),
                scale: 1.,
                ..Default::default()
            };
            let bag = BagTarget {
                kind: HeldPropKind::Briefcase,
                hand: HandTarget {
                    point: [1.36, 0.79 + if interior_y.is_finite() { floor } else { 0. }, 1.05],
                    left: true,
                    radius_m: 0.024,
                    weight: 1.,
                    action: HandAction::Carry,
                    object_id: 20,
                    ..Default::default()
                },
                support: None,
            };
            let latch = HandTarget {
                point: [0.79, floor + 1.1, 1.4],
                left: false,
                action: HandAction::Grip,
                object_id: 21,
                ..bag.hand
            };
            let rich = NpcRichState {
                citizen_id: 3,
                interior_y,
                interaction: Some(InteractionPose { hand: Some(latch), bag: Some(bag), ..Default::default() }),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 3,
                agent_index: 0,
                agent: &actor,
                rich: Some(&rich),
                region_origin: [31., -18.],
                dist_to_cam: 1.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            let mut state = InteractionState::default();
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, 1. / 60.);
            state.pose_hands(&req, &mut pose, &bind, 1. / 60.);
            let report = state.measure(&req, &pose, &bind, None, None, &|_, _| f64::from(floor));
            let target = Vec3::from(report.carry.unwrap().target_world);
            assert!(target.distance(Vec3::new(32.36, floor + 0.79, -16.95)) < 1e-5);
            let latch_world = Vec3::from(report.target_world.unwrap());
            assert!(latch_world.distance(Vec3::new(31.79, floor + 1.1, -16.6)) < 1e-5);
        }
    }

    #[test]
    fn npc_live_motion_object_contact_bag_uses_the_free_hand() {
        use eo_sim::interaction::BagTarget;

        let bind = canonical_bip_bind();
        let actor = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut lib = Library::default();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; crate::props::HANDHELD_PROP_COUNT];
        let kind = HeldPropKind::Briefcase;
        lib.meta.handheld_prop_models[crate::props::prop_slot(kind).unwrap()] = 19;
        let bag = BagTarget {
            kind,
            hand: HandTarget {
                point: [0.36, 0.79, 0.05],
                normal: Vec3::Y.to_array(),
                up: Vec3::Y.to_array(),
                left: true,
                action: HandAction::Carry,
                radius_m: 0.024,
                weight: 1.,
                object_id: 20,
            },
            support: None,
        };
        let mut state = InteractionState::default();
        for (held, action) in [
            (HeldPropKind::None, HandAction::Press),
            (HeldPropKind::Phone, HandAction::Carry),
            (HeldPropKind::CoffeeCup, HandAction::Carry),
        ] {
            let hand = HandTarget {
                point: [-0.21, 1.06, 0.28],
                object_id: if held == HeldPropKind::Phone { belonging(3, Use::Read) } else { 11 },
                action,
                left: false,
                radius_m: 0.041,
                ..bag.hand
            };
            let rich = NpcRichState {
                held_prop: held,
                citizen_id: 3,
                interaction: Some(InteractionPose { hand: Some(hand), bag: Some(bag), ..Default::default() }),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 3,
                agent_index: 0,
                agent: &actor,
                rich: Some(&rich),
                region_origin: [0.; 2],
                dist_to_cam: 1.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            for _ in 0..60 {
                let mut pose = BipPose::bind(&bind);
                state.update(&req, rich.interaction, &pose, 1. / 60.);
                state.pose_body(&req, &mut pose, &bind, None, &|_, _| 0.);
                state.pose_hands(&req, &mut pose, &bind, 1. / 60.);
                let socket = |right| pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1., right);
                let hands = LiveHands { left: socket(false), right: socket(true) };
                let prop = crate::props::emit_bag(&lib, &actor, Some(&hands), bag, [0.; 2], state.bag_hook(&req, &pose)).unwrap();
                let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 0.);
                assert_eq!(report.object_id, Some(hand.object_id));
                let carrying = report.carry.unwrap();
                assert_eq!(carrying.object_id, bag.hand.object_id);
                assert_eq!(prop.model, 19);
                assert!(Vec3::from(prop.pos).distance(Vec3::from(carrying.hand_world)) < 1e-5);
            }
        }
    }

    #[test]
    fn npc_live_motion_object_contact_phone_draw_pause_return_and_reversal() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let path = root.join("public/assets/props/handheld/smartphone.glb");
        let mesh = crate::props::load_prop_glb(&path).unwrap();
        let min = Vec3::from(mesh.min);
        let max = Vec3::from(mesh.max);
        assert!(min.distance(PHONE_MIN) < 0.0001 && max.distance(PHONE_MAX) < 0.0001);
        let mut lib = Library::default();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; 6];
        lib.meta.handheld_prop_models[5] = 18;
        let bind = canonical_bip_bind();
        let body = Body { origin: Vec3::Y * 2., rotation: Quat::IDENTITY, scale: 1. };
        let actor = GpuAgent {
            pos: body.origin.to_array(),
            rot: body.rotation.to_array(),
            scale: body.scale,
            ..Default::default()
        };
        let mut state = InteractionState::default();
        let mut previous: Option<Vec3> = None;
        let mut first_draw = None;
        let dt = 1. / 60.;
        for frame in 0..160 {
            let held = frame < 70 || (78..100).contains(&frame);
            let hand = (held && !(40..52).contains(&frame)).then_some(HandTarget {
                point: [-0.13, 3.22, 0.34],
                action: HandAction::Carry,
                normal: Vec3::Y.to_array(),
                up: Vec3::Y.to_array(),
                radius_m: 0.018,
                weight: 1.,
                object_id: belonging(3, Use::Read),
                ..Default::default()
            });
            let rich = NpcRichState {
                citizen_id: 3,
                interior_y: 2.,
                held_prop: if held { HeldPropKind::Phone } else { HeldPropKind::None },
                set_down: [f32::NAN; 3],
                interaction: hand.map(|hand| InteractionPose { hand: Some(hand), ..Default::default() }),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 3,
                agent_index: 0,
                agent: &actor,
                rich: Some(&rich),
                region_origin: [0.; 2],
                dist_to_cam: 1.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, dt);
            state.pose_body(&req, &mut pose, &bind, None, &|_, _| 2.);
            let grip = state.pose_hands(&req, &mut pose, &bind, dt);
            let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 2.);
            let contact = state.phone().and_then(|phone| phone.contact);
            assert_eq!(grip.is_some(), held && contact.is_some());
            assert_eq!(report.object_attached, contact.is_some());
            if (30..105).contains(&frame) {
                assert!(contact.is_some(), "phone vanished on frame {frame}");
            }
            let Some(grip) = contact else { continue };
            let socket = |right| pose.hand_socket_world(body.origin, body.rotation, body.scale, right);
            let hands = LiveHands { left: socket(false), right: socket(true) };
            let (prop, receipt) = emit_with_grip_receipt(
                &lib, &actor, HeldPropKind::Phone, Some(&hands), 2., Some(grip),
            ).unwrap();
            assert_eq!(prop.model, 18);
            assert_eq!(receipt.unwrap().hand, "right");
            let origin = Vec3::from(prop.pos);
            let rotation = Quat::from_array(prop.rot);
            let gap = phone_pads(&pose, body, true).map(|(point, radius)| {
                let local = rotation.inverse() * (point - origin);
                local.distance(local.clamp(min, max)) - radius
            }).fold(f32::INFINITY, f32::min);
            assert!(gap.abs() < 0.001, "pad gap {gap} on frame {frame}");
            if let Some(last) = previous {
                assert!(last.distance(origin) < 0.09, "handset jump on frame {frame}");
            } else {
                first_draw = Some(origin);
            }
            previous = Some(origin);
            if frame == 35 {
                assert!(origin.y - first_draw.unwrap().y > 0.15);
                assert!((rotation * Vec3::Z).y > 0.25);
            }
        }
        assert!(state.phone().is_none());
        assert!(previous.unwrap().distance(first_draw.unwrap()) < 0.16);
    }

    #[test]
    fn npc_live_motion_object_contact_first_visible_carry_starts_at_the_grip() {
        let bind = canonical_bip_bind();
        let actor = GpuAgent {
            pos: [3., 1., -5.],
            rot: Quat::IDENTITY.to_array(),
            scale: 1.,
            ..Default::default()
        };
        let target = Vec3::new(2.79, 2.06, -4.72);
        let rich = NpcRichState {
            citizen_id: 73,
            interior_y: 1.,
            held_prop: HeldPropKind::CoffeeCup,
            interaction: Some(InteractionPose {
                hand: Some(HandTarget {
                    point: [target.x - 3., target.y, target.z + 5.],
                    action: HandAction::Carry,
                    normal: Vec3::Y.to_array(),
                    up: Vec3::Y.to_array(),
                    radius_m: 0.041,
                    object_id: belonging(73, Use::Carry),
                    weight: 1.,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let req = LiveHeroRequest {
            citizen_key: 73,
            agent_index: 0,
            agent: &actor,
            rich: Some(&rich),
            region_origin: [3., -5.],
            dist_to_cam: 2.65,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: 12.,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            dna: None,
            emit_strands: false,
            pose_override: None,
        };
        for hz in [10, 15, 20, 60] {
            let dt = 1. / hz as f32;
            let mut state = InteractionState::default();
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, dt);
            state.pose_body(&req, &mut pose, &bind, None, &|_, _| 1.);
            let cup = state.pose_hands(&req, &mut pose, &bind, dt).unwrap();
            let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 1.);
            assert!(report.object_attached && !report.fixed_contact);
            assert!(cup.position.distance(target) < 0.025, "{hz} Hz: {report:?}");
            assert!(report.grip_error_m.unwrap() < 0.025, "{hz} Hz: {report:?}");
            assert!(report.penetration_m < 0.003, "{hz} Hz: {report:?}");
        }
    }

    #[test]
    fn npc_live_motion_object_contact_barista_lifts_the_supported_order_with_the_free_hand() {
        let bind = canonical_bip_bind();
        let mut lib = Library::default();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; 4];
        lib.meta.handheld_prop_models[3] = 17;
        let actor = GpuAgent {
            pos: [3., 1., -5.],
            rot: Quat::IDENTITY.to_array(),
            scale: 1.,
            ..Default::default()
        };
        let mut state = InteractionState::default();
        let origin = Vec3::new(2.74, 1.995, -4.55);
        let carry_at = Vec3::new(2.79, 2.06, -4.72);
        let id = belonging(72, Use::Carry);
        let mut previous = origin;
        let mut step = 0.0f32;
        let mut final_position = origin;
        let dt = 1. / 60.;
        for frame in 0..155 {
            let lifted = frame >= 60;
            let steaming = frame >= 105;
            let cup = HandTarget {
                point: if lifted { carry_at } else { origin }.to_array(),
                action: if lifted { HandAction::Carry } else { HandAction::Grip },
                normal: Vec3::Y.to_array(),
                up: Vec3::Y.to_array(),
                object_id: id,
                weight: 1.,
                radius_m: 0.041,
                ..Default::default()
            };
            let control = HandTarget {
                point: [3.14, 2.25, -4.58],
                action: HandAction::Press,
                normal: Vec3::NEG_Z.to_array(),
                up: Vec3::Y.to_array(),
                left: true,
                object_id: 42,
                weight: 1.,
                radius_m: 0.012,
            };
            let rich = NpcRichState {
                citizen_id: 73,
                interior_y: 1.,
                held_prop: if lifted { HeldPropKind::CoffeeCup } else { HeldPropKind::None },
                set_down: if lifted { [f32::NAN; 3] } else { origin.to_array() },
                interaction: Some(InteractionPose {
                    hand: Some(if steaming { control } else { cup }),
                    carry: steaming.then_some(cup),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 73,
                agent_index: 0,
                agent: &actor,
                rich: Some(&rich),
                region_origin: [0.; 2],
                dist_to_cam: 2.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, dt);
            let grip = state.pose_hands(&req, &mut pose, &bind, dt);
            let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 1.);
            let point = if lifted {
                assert!(state.placed_cup().is_none());
                let socket = |right| pose.hand_socket_world(Vec3::from(actor.pos), Quat::IDENTITY, 1., right);
                let hands = LiveHands { left: socket(false), right: socket(true) };
                let (emitted, receipt) = emit_with_grip_receipt(&lib, &actor, rich.held_prop, Some(&hands), 1., grip).unwrap();
                assert_eq!(receipt.unwrap().hand, "right");
                let centre = Vec3::from(emitted.pos);
                let contact = if steaming {
                    assert_eq!(report.object_id, Some(control.object_id));
                    let carry = report.carry.unwrap();
                    assert_eq!(carry.object_id, id);
                    carry.object_world
                } else {
                    assert_eq!(report.object_id, Some(id));
                    report.object_world
                };
                assert!(centre.distance(Vec3::from(contact.unwrap())) < 0.0001);
                centre
            } else {
                assert!(grip.is_none());
                assert_eq!(report.object_id, Some(id));
                state.placed_cup().unwrap()
            };
            step = step.max(point.distance(previous));
            previous = point;
            final_position = point;
        }
        assert!(step < 0.06, "barista cup travelled {step} m/frame");
        assert!(final_position.distance(carry_at) < 0.05);
    }

    fn table_handoff(pause_at: Option<u32>) {
        let bind = canonical_bip_bind();
        let mut lib = Library::default();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; 6];
        lib.meta.handheld_prop_models[3] = 17;
        lib.meta.handheld_prop_models[5] = 18;
        let actor = GpuAgent {
            pos: [31., 2., -6.],
            rot: Quat::IDENTITY.to_array(),
            scale: 1.,
            ..Default::default()
        };
        let mut state = InteractionState::default();
        let mut previous_cup: Option<Vec3> = None;
        let mut worst_step = 0.0f32;
        let mut worst_tick = 0;
        let mut worst_slide = 0.0f32;
        let mut worst_height = 0.0f32;
        let mut worst_rim = 0.0f32;
        let mut swing_height = 0.0f32;
        let mut saw_phone = false;
        let table = Vec3::new(30.92, 2.84, -5.55);
        let dt = 1. / 60.;
        let pause_duration: u32 = if pause_at.is_some() { 120 } else { 0 };
        for tick in 0..560 + pause_duration {
            let elapsed = pause_at.map_or(0, |start| tick.saturating_sub(start));
            let paused = pause_at.is_some_and(|start| tick >= start && elapsed < pause_duration);
            let frame = tick - elapsed.min(pause_duration);
            let region = if frame < 160 { [31., -6.] } else { [40., -15.] };
            let offset = Vec3::new(region[0] as f32, 0., region[1] as f32);
            let relative = |p: Vec3| (p - offset).to_array();
            let seat = SeatTarget {
                point: relative(Vec3::new(31., 2.46, -6.)),
                weight: if frame < 90 {
                    frame as f32 / 90.
                } else {
                    (1. - (frame as f32 - 455.) / 90.).clamp(0., 1.)
                },
                ..Default::default()
            };
            let sipping = (100..400).contains(&frame);
            let phone = (400..455).contains(&frame);
            let held_prop = if sipping {
                HeldPropKind::CoffeeCup
            } else if phone {
                HeldPropKind::Phone
            } else {
                HeldPropKind::None
            };
            let hand = (!paused && (sipping || phone && !(436..448).contains(&frame))).then(|| {
                HandTarget {
                    point: relative(if phone {
                        Vec3::new(30.87, 3.07, -5.66)
                    } else {
                        Vec3::new(30.79, 2.91, -5.72)
                    }),
                    action: if phone {
                        HandAction::Carry
                    } else {
                        HandAction::Drink
                    },
                    normal: Vec3::Y.to_array(),
                    up: Vec3::Y.to_array(),
                    radius_m: if phone { 0.018 } else { 0.041 },
                    weight: 1.,
                    object_id: belonging(3, if phone { Use::Read } else { Use::Carry }),
                    ..Default::default()
                }
            });
            let rich = NpcRichState {
                citizen_id: 3,
                interior_y: 2.,
                held_prop,
                hint_progress: if sipping {
                    (frame - 100) as f32 / 300.
                } else {
                    f32::NAN
                },
                set_down: if sipping {
                    [f32::NAN; 3]
                } else {
                    relative(table)
                },
                interaction: Some(InteractionPose {
                    hand,
                    seat: (seat.weight > 0.).then_some(seat),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 3,
                agent_index: 0,
                agent: &actor,
                rich: Some(&rich),
                region_origin: region,
                dist_to_cam: 1.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, dt);
            state.pose_body(&req, &mut pose, &bind, None, &|_, _| 2.);
            let grip = state.pose_hands(&req, &mut pose, &bind, dt);
            let data = state.measure(&req, &pose, &bind, None, None, &|_, _| 2.);
            worst_slide = worst_slide.max(data.foot_slide_m);
            worst_height = worst_height.max(data.sole_error_m);
            for (_, _, foot, _) in LEGS {
                swing_height = swing_height.max(pose.pos[foot].y - bind[foot][1]);
            }
            let prop = grip.map(|grip| {
                let socket = |right| {
                    pose.hand_socket_world(Vec3::from(actor.pos), Quat::IDENTITY, 1., right)
                };
                let hands = LiveHands {
                    left: socket(false),
                    right: socket(true),
                };
                emit_with_grip_receipt(&lib, &actor, held_prop, Some(&hands), 2., Some(grip))
                    .unwrap()
                    .0
            });
            let cup = if sipping {
                let item = prop.unwrap();
                assert_eq!(item.model, 17);
                let centre = Vec3::from(item.pos);
                if pause_at.is_some() && frame == 399 {
                    assert!(
                        centre.distance(table) < 0.002,
                        "cup must return before release"
                    );
                }
                if paused && elapsed == pause_duration - 1 {
                    assert!(
                        centre.distance(table) < 0.015,
                        "paused cup must rest on the table"
                    );
                }
                let settled = !paused && (elapsed == 0 || elapsed > pause_duration + 60);
                if (235..269).contains(&frame) && settled {
                    let rim = centre + Quat::from_array(item.rot) * Vec3::new(0., 0.075, -0.041);
                    let lips = Vec3::from(actor.pos)
                        + pose.pos[J_JAW]
                        + pose.dq[J_JAW] * Vec3::new(0., 0.028, 0.035);
                    worst_rim = worst_rim.max(lips.distance(rim));
                }
                centre
            } else {
                let centre = state.placed_cup().unwrap();
                if phone && frame >= 430 {
                    let phone = prop.unwrap();
                    assert_eq!(phone.model, 18);
                    let screen = Quat::from_array(phone.rot) * Vec3::Z;
                    assert!(screen.y > 0.25 && screen.z < -0.75);
                    assert!(centre.distance(table) < 0.002);
                    saw_phone = true;
                }
                centre
            };
            if let Some(prev) = previous_cup {
                let step = cup.distance(prev);
                if step > worst_step {
                    worst_step = step;
                    worst_tick = tick;
                }
            }
            previous_cup = Some(cup);
        }
        eprintln!(
            "table handoff {pause_at:?} {worst_step:.6} m/frame at tick {worst_tick}, rim {worst_rim:.6} m, shoe slide {worst_slide:.6} m, planted height {worst_height:.6} m, swing {swing_height:.6} m"
        );
        assert!(saw_phone);
        assert!(worst_step < 0.07 && worst_rim < 0.005);
        assert!(worst_slide < 0.008 && worst_height < 0.008);
        assert!((0.03..0.085).contains(&swing_height));
    }

    #[test]
    fn npc_live_motion_object_contact_open_hand_tracks_surface_without_cutting_through() {
        let bind = canonical_bip_bind();
        let actor = GpuAgent {
            pos: [2., 1., 5.],
            rot: Quat::IDENTITY.to_array(),
            scale: 1.,
            ..Default::default()
        };
        for fps in [12usize, 30, 60] {
            let dt = 1. / fps as f32;
            let mut state = InteractionState::default();
            let mut depth = 0.0f32;
            let mut miss = 0.0f32;
            let mut count = 0;
            let mut low = f32::INFINITY;
            let mut high = f32::NEG_INFINITY;
            let mut previous = None::<Vec3>;
            let mut peak = 0.0f32;
            for frame in 0..fps * 6 {
                let t = frame as f32 * dt;
                let travel = 0.18 * (0.8 * (t * 4.5).sin() - 0.2);
                let paused = (2.0..2.6).contains(&t);
                let hand = HandTarget {
                    point: [travel, 2.06, 0.51],
                    normal: Vec3::Y.to_array(),
                    up: Vec3::Z.to_array(),
                    radius_m: 0.032,
                    action: HandAction::Sweep,
                    object_id: 44,
                    weight: 1.,
                    ..Default::default()
                };
                let rich = NpcRichState {
                    citizen_id: 87,
                    interaction: Some(InteractionPose {
                        hand: (!paused).then_some(hand),
                        fatigue: 0.36,
                        age_years: 51.,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                let req = LiveHeroRequest {
                    citizen_key: 87,
                    agent_index: 0,
                    agent: &actor,
                    rich: Some(&rich),
                    region_origin: [2., 5.],
                    dist_to_cam: 2.,
                    seated_wheel_local: None,
                    seated_steer_rad: 0.,
                    ev100: 12.,
                    cold_fog: 0.,
                    rain_wetness: 0.,
                    wind_world: Vec3::ZERO,
                    dna: None,
                    emit_strands: false,
                    pose_override: None,
                };
                let mut pose = BipPose::bind(&bind);
                state.update(&req, rich.interaction, &pose, dt);
                state.pose_body(&req, &mut pose, &bind, None, &|_, _| 1.);
                state.pose_hands(&req, &mut pose, &bind, dt);
                let r = state.measure(&req, &pose, &bind, None, None, &|_, _| 1.);
                let wrist = pose.pos[J_R_HAND];
                if let Some(last) = previous.replace(wrist) {
                    peak = peak.max(wrist.distance(last));
                }
                assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
                if (2.45..2.6).contains(&t) {
                    assert!(r.hand_weight < 0.2);
                }
                if !paused && r.hand_weight > 0.99 && ((1.0..2.0).contains(&t) || t >= 3.6) {
                    let x = r.hand_world.unwrap()[0];
                    assert!(r.fixed_contact);
                    count += 1;
                    depth = depth.max(r.penetration_m);
                    if r.hand_error_m.unwrap() > 0.012 && r.hand_error_m.unwrap() > miss {
                        eprintln!("surface reach {fps}Hz at {t:.3}s actual {:?} goal {:?}, weight {:.4}",r.hand_world,r.target_world,r.hand_weight);
                    }
                    miss = miss.max(r.hand_error_m.unwrap());
                    low = low.min(x);
                    high = high.max(x);
                }
            }
            eprintln!(
                "sweep {fps} Hz, touched {count} frames, span {:.4} m, error {miss:.5} m, penetration {depth:.6} m, wrist step {peak:.5} m",
                high - low
            );
            assert!(count > fps * 3 && high - low > 0.23);
            assert!(depth < 0.003 && miss < 0.015);
            assert!(peak * (fps as f32) < 6.);
        }
    }

    #[test]
    fn npc_live_motion_object_contact_drink_uses_the_emitted_prop_and_releases() {
        let bind = canonical_bip_bind();
        let mut lib = Library::default();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; 4];
        lib.meta.handheld_prop_models[3] = 17;
        let mut rich = NpcRichState {
            citizen_id: 17,
            held_prop: HeldPropKind::CoffeeCup,
            ..Default::default()
        };
        let mut actor = GpuAgent {
            pos: [2., 1., 5.],
            rot: Quat::IDENTITY.to_array(),
            scale: 1.,
            ..Default::default()
        };
        let mut state = InteractionState::default();
        let mut previous: Option<Vec3> = None;
        let mut worst_rim = 0.0f32;
        let mut peak_step = 0.0f32;
        let mut peak_joint = 0.0f32;
        let mut prev_pose: Option<BipPose> = None;
        let mut peak_drift = 0.0f32;
        let dt = 1. / 60.;
        for frame in 0..300 {
            // The world origin moves with the region. The prop and its hand
            // must stay together even when the region origin changes.
            actor.pos[0] = 2. + (frame as f32 * 0.035).sin() * 0.10;
            let region = if frame < 110 { [2., 5.] } else { [-4., 3.] };
            let hand = HandTarget {
                point: [
                    actor.pos[0] - region[0] as f32 - 0.19,
                    2.14,
                    5.34 - region[1] as f32,
                ],
                normal: Vec3::NEG_X.to_array(),
                up: Vec3::Y.to_array(),
                radius_m: 0.038,
                action: if frame < 90 {
                    HandAction::Carry
                } else {
                    HandAction::Drink
                },
                object_id: 11,
                weight: 1.,
                ..Default::default()
            };
            rich.interaction = (frame < 200).then_some(InteractionPose {
                hand: Some(hand),
                fatigue: 0.28,
                age_years: 62.,
                ..Default::default()
            });
            let req = LiveHeroRequest {
                citizen_key: 17,
                agent_index: 0,
                agent: &actor,
                rich: Some(&rich),
                region_origin: region,
                dist_to_cam: 1.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, dt);
            state.pose_body(&req, &mut pose, &bind, None, &|_, _| 1.);
            let grip = state.pose_hands(&req, &mut pose, &bind, dt);
            let data = state.measure(&req, &pose, &bind, None, None, &|_, _| 1.);
            assert!(!data.fixed_contact, "portable cup at frame {frame}");
            if let Some(before) = prev_pose.replace(pose.clone()) {
                for (joint, parent) in JOINT_PARENT.iter().enumerate() {
                    let q0 = parent.map_or(before.dq[joint], |j| {
                        before.dq[j].inverse() * before.dq[joint]
                    });
                    let q1 =
                        parent.map_or(pose.dq[joint], |j| pose.dq[j].inverse() * pose.dq[joint]);
                    let delta = 2. * (q0.inverse() * q1).normalize().w.abs().clamp(0., 1.).acos();
                    if delta >= 0.65 {
                        eprintln!("joint {joint} frame {frame}: {delta:.4} rad");
                    }
                }
            }
            peak_joint = peak_joint.max(data.max_joint_delta_rad);
            peak_drift = peak_drift.max(max_bone_length_drift_mm(&pose, &bind));
            if frame >= 200 {
                assert!(grip.is_none());
                continue;
            }
            let socket =
                |right| pose.hand_socket_world(Vec3::from(actor.pos), Quat::IDENTITY, 1., right);
            let hands = LiveHands {
                left: socket(false),
                right: socket(true),
            };
            let (cup, emission) = emit_with_grip_receipt(
                &lib,
                &actor,
                HeldPropKind::CoffeeCup,
                Some(&hands),
                1.,
                grip,
            )
            .unwrap();
            assert_eq!(emission.unwrap().hand, "right");
            let centre = Vec3::from(cup.pos);
            assert!(centre.distance(Vec3::from(data.hand_world.unwrap())) < 0.0001);
            if let Some(last) = previous {
                peak_step = peak_step.max(centre.distance(last));
            }
            previous = Some(centre);
            if frame >= 160 {
                let rim = centre + Quat::from_array(cup.rot) * Vec3::new(0., 0.075, -0.041);
                let lips = Vec3::from(actor.pos)
                    + pose.pos[J_JAW]
                    + pose.dq[J_JAW] * Vec3::new(0., 0.028, 0.035);
                worst_rim = worst_rim.max(rim.distance(lips));
            }
        }
        eprintln!(
            "rim error {worst_rim:.6} m, cup step {peak_step:.6} m, joint step {peak_joint:.6} rad, bone drift {peak_drift:.6} mm"
        );
        assert!(worst_rim < 0.005);
        assert!(peak_step < 0.085);
        assert!(peak_joint < 0.65);
        assert!(peak_drift < 0.1);
        assert!(!state.active());
    }
}
