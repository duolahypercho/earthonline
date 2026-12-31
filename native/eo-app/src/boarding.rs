//! The presentation of an F interaction follows fixed player ticks. The collision world
//! resolves both the route and the final handoff to the same vehicle.
use eo_agents::{library::Library, occupants::{self, openings, Posture}};
use eo_agents::occupants::door_clear::{self, Clear, Give};
use eo_agents::occupants::transfer_pose::{self, Grip, Live};
use eo_agents::vehicle_rig;
use glam::{Affine3A, Vec3};
use eo_agents::npc_live_motion::pull_out::PullOut;
use eo_player::{BoardingTarget, CollisionWorld, Mode, Player, StepInput, character::Character, harbour::{DeckPose, Motor}};
use glam::{DQuat, DVec3};

/// The pace at a car's side; from some steps off the walker jogs and slows over the last `SLOW_M`.
const WALK_MPS: f64 = 1.65;
const JOG_MPS: f64 = 3.0;
const SLOW_M: f64 = 0.8;
pub(crate) const CAR_ENTRY_SECONDS: f64 = 1.8;
/// The share of the get-in after which the first foot is in and it is no longer given up.
const FOOT_IN: f64 = 0.52;
/// The pulled door swings the last of the way by itself.
const LET_GO_RAD: f32 = 0.1;
/// A door that opens less than this leaves no room to start in while it swings.
const NARROW_RAD: f32 = 1.05;
/// A second press or a move key this soon is the same press.
const SAME_PRESS_SECONDS: f64 = 0.25;
const CAR_EXIT_SECONDS: f64 = 2.0;
/// (`--car-openings`) The hand on the part while it starts to move, then back to the side.
const PULL_SECONDS: f64 = 0.45;
const RELEASE_SECONDS: f64 = 0.3;
/// (`--car-openings`) Before a door opens from inside, the right hand puts the selector in P.
const PARK_SECONDS: f64 = 0.5;
/// (`--car-openings`) From one front seat to the other.
const SLIDE_SECONDS: f64 = 1.25;

#[derive(Clone, Copy)]
pub struct Frame {
    pub driver: Option<DriverFrame>,
    pub position: DVec3,
    pub orientation: DQuat,
    pub posture: Option<Posture>,
    pub walk_metres: f64,
    pub walk_speed: f64,
    pub door: Option<(usize, f32)>,
    /// The door is somebody else's and stays shut ([`Transfer::try_door`]): no car of the player's.
    pub trying: bool,
    /// The hand's work at a lid or a rear door ([`Transfer::hand`]): nobody gets in.
    pub part: bool,
    /// The side of the car whose door is used (plus: its left), 0 where no door of a car is: a
    /// body sliding across the seats is on the other side for a while.
    pub side: f64,
    /// (`--car-openings`) What the body does beside its baked pose ([`pose_body`]).
    pub live: Live,
}

/// (`--car-openings`) `frame`'s hand, side and way across on `person`, whose posture is applied:
/// rows for the live palette. Nothing without them.
pub fn pose_body(lib: &Library, frame: &Frame, person: &mut eo_agents::GpuAgent, rows: &mut Vec<[f32; 4]>) {
    transfer_pose::pose(lib, person, rows, &frame.live);
}

/// The palm is on a point when the wrist stops no farther short of it, pose metres.
const ON_M: f32 = 0.025;
/// A front door's check stops as a person uses them to get in, degrees, widest first.
const CHECK_STOPS_DEG: [f32; 4] = [70.0, 65.0, 60.0, 55.0];

/// When the front door moves in the get-in clip (run backwards: the get-out), as phases: it
/// starts only once the palm is on its handle, and shuts only once it is on the inner pull.
#[derive(Clone, Copy, Debug)]
struct Swing {
    open_from: f32,
    /// The check stop the door stands at to get in, as a share of its travel.
    share: f32,
    close_from: f32,
    close_to: f32,
    /// The inner pull's place along the leaf: 1 by the handle, less toward the hinge.
    pull: f32,
    /// The lean-out the pull takes ([`transfer_pose::lean_out`]'s amount).
    lean: f32,
    /// The step back out of the opening door's way, toward the tail, world-scale metres.
    aside: f64,
}

impl Default for Swing {
    fn default() -> Self {
        Self { open_from: 0.12, share: 1.0, close_from: 0.79, close_to: 0.975, pull: 1.0, lean: 1.0, aside: 0.0 }
    }
}

impl Swing {
    fn door(&self, phase: f32) -> f32 {
        self.share * occupants::smooth(self.open_from, self.open_from + 0.245, phase) * (1.0 - occupants::smooth(self.close_from, self.close_to, phase))
    }

    /// The share of the step back the body has taken at `phase` (`body`: its
    /// own, later at a narrow door), and each foot's beside it (the one by the tail first), with how far that foot is off the ground (m).
    fn step(&self, phase: f32, body: f32) -> (f32, [(f32, f32); 2]) {
        let back = 1.0 - occupants::smooth(0.30, 0.44, body);
        let foot = |late: f32| {
            let u = ((phase - self.open_from - late) / 0.12).clamp(0.0, 1.0);
            (occupants::smooth(0.0, 1.0, u) * back, 0.03 * (u * std::f32::consts::PI).sin().powi(2))
        };
        // the hips between the two feet
        let feet = [foot(-0.02), foot(0.035)];
        ((feet[0].0 + feet[1].0) * 0.5, feet)
    }
}

/// The body's place in the car's own frame (world-scale metres) at `phase` of the get-in from
/// `station` into `seat`, on `side` (occupants::entry_path).
fn entry_root(station: DVec3, seat: DVec3, side: f64, phase: f32) -> (DVec3, DQuat) {
    let unit = eo_data::groundscale::people() as f32;
    let (root, yaw) = occupants::entry_path(station.as_vec3(), seat.as_vec3(), side as f32, unit, phase);
    (root.as_dvec3(), DQuat::from_rotation_y(f64::from(yaw)))
}

/// The wrist's miss to `point` (car frame, world-scale) by the get-in pose at `phase`.
#[allow(clippy::too_many_arguments)]
fn entry_miss(library: &Library, seat_height: f32, station: DVec3, seat: DVec3, side: f64, across: bool, phase: f32, point: DVec3, palm_up: bool, lean: f32) -> Option<f32> {
    let mut pose = transfer_pose::sample(library, Posture::car_entry(phase, seat_height))?;
    if across {
        pose = transfer_pose::mirror(&pose);
    }
    let (root, turn) = entry_root(station, seat, side, phase);
    let target = (turn.inverse() * (point - root) / eo_data::groundscale::people()).as_vec3();
    if lean > 0.0 {
        transfer_pose::lean_out(&mut pose, target, lean);
    }
    Some(transfer_pose::miss(&pose, across, target, palm_up))
}

/// (`--car-openings`) Where a person stands to take `part` shut, or open at `t`: the marks
/// (body space, unscaled) and bend of the knees from which the right palm lands on it, the
/// easiest first. Empty: out of an arm's reach from anywhere.
pub fn stands(library: &Library, part: &openings::Part, t: f32) -> Vec<(Vec3, f32)> {
    let scale = eo_data::groundscale::vehicles() as f32;
    let people = eo_data::groundscale::people() as f32;
    let point = part.hand_at(t);
    let beside = part.out.cross(Vec3::Y);
    let turn = glam::Quat::from_rotation_y((-part.out.x).atan2(-part.out.z));
    let mut found = Vec::new();
    for crouch in [0.0, 0.15, 0.3, 0.45] {
        let Some(mut pose) = transfer_pose::sample(library, Posture::Entry(0.0)) else { return found };
        if crouch > 0.0 {
            transfer_pose::crouch(&mut pose, crouch);
        }
        for d in [0.5, 0.45, 0.4, 0.62, 0.35, 0.3, 0.24] {
            for lat in [0.0, -0.18, 0.18, -0.32, 0.32] {
                let mark = (point + part.out * d + beside * lat).with_y(0.0);
                let target = turn.inverse() * ((point - mark) * scale) / people;
                if transfer_pose::miss(&pose, true, target, true) <= ON_M {
                    found.push((mark, crouch));
                }
            }
        }
    }
    found
}

/// (`--car-openings`) The front doors and points of the car a transfer works.
struct Cabin {
    /// The door beside the seat the player uses: the driver's, or across the car.
    door: openings::Part,
    shifter: Option<Vec3>,
    /// The left hand's place on the rim.
    rim: Option<Vec3>,
    /// The door as it is built, for the body to keep out of.
    leaf: Option<&'static door_clear::Leaf>,
    swing: Swing,
    /// What the body gives to stay out of it, evenly from phase [`GIVE_FROM`] to the end, car axes.
    gives: Vec<Give>,
}

/// After the step back, fade the pose correction in at the same rate as
/// the load on the shoulders. A faster fade snaps the free hand forward.
const GIVE_FROM: f32 = 0.32;
const GIVE_FULL: f32 = GIVE_FROM + 0.08;
/// Sample door clearance at the simulation tick interval so that the
/// closing edge cannot travel a hand's width between two corrections.
const GIVES: usize = ((1.0 - GIVE_FROM as f64) * CAR_ENTRY_SECONDS / eo_player::tuning::FIXED_STEP_S).ceil() as usize;
const GIVE_ROUNDS: usize = 10;

impl Cabin {
    fn of(rig: &vehicle_rig::Rig, side: f64) -> Option<Self> {
        let id = if side > 0.0 { "FL" } else { "FR" };
        Some(Self { door: openings::Part::new(rig.openings.get(id)?, rig.size)?, shifter: rig.points.shifter, rim: rig.points.grips.map(|g| g[1]), leaf: None, swing: Swing::default(), gives: vec![] })
    }

    /// The phase at which the closing leaf is within [`LET_GO_RAD`] of shut.
    fn let_go(&self) -> f32 {
        let full = self.door.opening.hinge.map_or(1.0, |h| h.1.abs()).max(LET_GO_RAD);
        let (mut a, mut b) = (self.swing.close_from, self.swing.close_to);
        for _ in 0..12 {
            let c = (a + b) * 0.5;
            if self.swing.door(c) * full > LET_GO_RAD { a = c } else { b = c }
        }
        b
    }

    /// The body's own phase: at a door that opens less than [`NARROW_RAD`] it waits for the leaf.
    fn body_phase(&self, phase: f32) -> f32 {
        if self.door.opening.hinge.is_none_or(|h| h.1.abs() >= NARROW_RAD) {
            return phase;
        }
        phase - 0.1 * occupants::smooth(0.12, 0.24, phase) * (1.0 - occupants::smooth(0.45, 0.70, phase))
    }

    /// The first phase at which the palm is on the handle (`outer`) from `mark`, if any.
    #[allow(clippy::too_many_arguments)]
    fn within_reach(&self, library: &Library, seat_height: f32, mark: DVec3, seat: DVec3, side: f64, across: bool, outer: DVec3) -> Option<f32> {
        [0.12, 0.13, 0.14, 0.15].into_iter()
            .find(|&from| entry_miss(library, seat_height, mark, seat, side, across, from, outer, true, 0.0).is_some_and(|m| m <= ON_M))
    }

    /// Where the body is at `phase` of the way in from `station` to the seat at `at` (world), how it
    /// is turned, and what its hands and feet do.
    #[allow(clippy::too_many_arguments)]
    fn way(&self, car: &eo_player::vehicle::Vehicle, world: &CollisionWorld, station: DVec3, at: DVec3, side: f64, across: bool, phase: f32) -> (DVec3, DQuat, Live) {
        let (datum, rotation) = (car.datum(world), car.pose(world).1);
        let back = rotation.inverse();
        let (root, turned) = entry_root(back * (station - datum), back * (at - datum), side, self.body_phase(phase));
        let mut position = datum + rotation * root;
        let mut live = Live { mirrored: across, ..Default::default() };
        if self.swing.aside > 0.0 {
            // back out of the door's way, a foot at a time
            let (share, feet) = self.swing.step(phase, self.body_phase(phase));
            let tail = rotation * DVec3::NEG_Z * self.swing.aside;
            // (the hips a little lower while the feet are apart)
            let size = (self.swing.aside as f32 / 0.2).min(1.0);
            let low = 0.025 * size * (1.0 - occupants::smooth(0.0, 0.5, ((phase - self.swing.open_from) / 0.155 - 0.5).abs()));
            position += tail * f64::from(share) - DVec3::Y * f64::from(low);
            let feet = feet.map(|(own, lift)| (tail * f64::from(own - share)).as_vec3() + Vec3::Y * (lift * size + low));
            live.feet = if across { feet } else { [feet[1], feet[0]] };
        }
        live.grip = door_grip(self, car, world, position, phase, across);
        live.give = self.give(rotation, phase);
        (position, rotation * turned, live)
    }

    /// What the body gives at `phase`, world axes.
    fn give(&self, rotation: DQuat, phase: f32) -> Option<Give> {
        (!self.gives.is_empty() && phase > GIVE_FROM && phase < 1.0)
            .then(|| Give::at(&self.gives, (phase - GIVE_FROM) / (1.0 - GIVE_FROM) * (self.gives.len() - 1) as f32).turned(rotation.as_quat()))
    }

    /// The pose at `phase` of the way in before it gives, its turn, the hand's grip and its place.
    fn posed(&self, way: &Way, phase: f32) -> Option<(eo_agents::pose_pool::BipPose, glam::Quat, Option<Grip>, DVec3)> {
        let (position, turn, live) = self.way(way.car, way.world, way.station, way.at, way.side, way.across, phase);
        let mut pose = transfer_pose::sample(way.library, Posture::car_entry(self.body_phase(phase), way.seat_height))?;
        transfer_pose::change(&mut pose, turn.as_quat(), eo_data::groundscale::people() as f32, &Live { give: None, ..live });
        Some((pose, turn.as_quat(), live.grip, position))
    }

    /// How deep the opening leaf goes into the trunk or the head on the way in, body metres.
    fn swept(&self, way: &Way) -> f32 {
        use eo_agents::pose_pool as pp;
        let Some(leaf) = self.leaf else { return 0.0 };
        let people = eo_data::groundscale::people() as f32;
        let flip = Vec3::new(self.door.out.x.signum(), 1.0, 1.0);
        // At the fastest part of a swing the edge can travel several
        // centimetres per tick. Check the space between end poses too.
        let tick = (eo_player::tuning::FIXED_STEP_S / CAR_ENTRY_SECONDS / 4.0) as f32;
        let swing = self.swing.open_from;
        (0..=(0.245 / tick).ceil() as usize).filter_map(|k| {
            let phase = swing + tick * k as f32;
            let (pose, turn, _, position) = self.posed(way, phase)?;
            let door = door_keep(self, way.car, way.world, position, self.swing.door(phase), phase, 1.0)?;
            [(pp::J_L_THIGH, 0.09), (pp::J_R_THIGH, 0.09), (pp::J_L_UARM, 0.07), (pp::J_R_UARM, 0.07), (pp::J_HEAD, 0.09)].into_iter()
                .map(|(j, radius)| radius + door_clear::AIR - leaf.gap(door.unswing.transform_point3(door.car.transform_point3(turn * pose.pos[j] * people)) * flip, 0.12)).reduce(f32::max)
        }).fold(0.0_f32, f32::max)
    }

    /// The mark (world) near `way`'s from which the palm is on the handle and the opening door
    /// needs the least of a step back: people stand by its rear edge, not before it.
    fn mark(&mut self, mut way: Way) -> DVec3 {
        let (datum, turn) = (way.car.datum(way.world), way.car.pose(way.world).1);
        let (from, back) = (way.station, turn.inverse());
        let outer = self.door.hand.as_dvec3() * eo_data::groundscale::vehicles();
        let mut best = (f64::INFINITY, from, self.swing.open_from);
        for (along, out) in [(0.0, 0.0), (-0.12, 0.0), (-0.24, 0.0), (-0.36, 0.0), (-0.48, 0.0), (-0.12, 0.1), (-0.24, 0.1), (-0.36, 0.1), (-0.48, 0.1)] {
            way.station = from + turn * DVec3::new(way.side * out, 0.0, along);
            let Some(open_from) = self.within_reach(way.library, way.seat_height, back * (way.station - datum), back * (way.at - datum), way.side, way.across, outer) else { continue };
            self.swing.open_from = open_from;
            let deep = [0.0, 0.15].map(|aside| { self.swing.aside = aside; f64::from(self.swept(&way)) });
            let cost = deep[0] + 2.0 * deep[1] + 0.03 * f64::from(along).hypot(out);
            if cost < best.0 { best = (cost, way.station, open_from); }
        }
        (self.swing.aside, self.swing.open_from) = (0.0, best.2);
        best.1
    }

    /// Lengthens the step back until the trunk, with the hand on the handle, is out of the door's
    /// way, then works out what the body gives on the rest of the way in.
    fn keep_clear(&mut self, way: &Way) {
        if self.leaf.is_none() { return; }
        #[cfg(test)]
        let start = std::time::Instant::now();
        let (car, world, people) = (way.car, way.world, eo_data::groundscale::people() as f32);
        let mut best = (self.swept(way), self.swing.aside);
        while best.0 > 0.0 && self.swing.aside < 0.45 {
            self.swing.aside += 0.05;
            let now = self.swept(way);
            if now < best.0 - 0.002 { best = (now, self.swing.aside); }
        }
        self.swing.aside = best.1;
        #[cfg(test)]
        eprintln!("STEP back {:.2} m, trunk still {:.1} cm in the door", best.1, best.0 * 100.0);
        let back = car.pose(world).1.as_quat().inverse();
        let phases: Vec<f32> = (0..=GIVES).map(|k| GIVE_FROM + (1.0 - GIVE_FROM) * k as f32 / GIVES as f32).collect();
        let Some(poses) = phases.iter().map(|&phase| self.posed(way, phase)).collect::<Option<Vec<_>>>() else { return };
        let mut gives = vec![Give::default(); phases.len()];
        for _ in 0..GIVE_ROUNDS {
            for ((give, (pose, turn, grip, position)), &phase) in gives.iter_mut().zip(&poses).zip(&phases) {
                let amount = occupants::smooth(GIVE_FROM, GIVE_FULL, phase) * (1.0 - occupants::smooth(0.95, 1.0, phase));
                let Some(clear) = door_keep(self, car, world, *position, self.swing.door(phase), phase, amount) else { return };
                *give = door_clear::more(pose.clone(), *turn, people, give.turned(back.inverse()), clear, *grip).turned(back);
            }
            door_clear::even(&mut gives);
        }
        // A wrist can change its nearest edge in a single simulation tick.
        // Blend the finished corrections across that handoff before fading
        // the endpoints. The grip still uses the current tick's handle pose.
        door_clear::even(&mut gives);
        #[cfg(test)]
        eprintln!("STEP and gives worked out in {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
        // nothing at either end, where the clip goes on without it
        self.gives = gives.iter().zip(phases).map(|(give, phase)| give.scaled(occupants::smooth(GIVE_FROM, GIVE_FULL, phase) * (1.0 - occupants::smooth(0.95, 1.0, phase)))).collect();
    }

    /// The inner pull, shut: the profile's, else inboard of the handle and nearer the hinge; then
    /// brought toward the hinge to the swing's share of the way, where a seated arm has it.
    fn inner(&self) -> Vec3 {
        let d = &self.door;
        let at = d.opening.inner_handle.unwrap_or_else(|| d.hand - d.out * 0.22 + Vec3::new(0.0, -0.1, (d.opening.pivot.z - d.hand.z).signum() * 0.2));
        let hinge = d.opening.pivot.with_y(at.y);
        hinge + (at - hinge) * self.swing.pull
    }

    /// Finds the door's times for this body by trying the hand: the mark to stand at (moved a
    /// little from `station` until the palm is on the handle), when the door may start, how far
    /// it may stand open to be shut from the seat, and when the palm is on the inner pull.
    fn time(&mut self, library: &Library, seat_height: f32, station: DVec3, seat: DVec3, side: f64, across: bool) -> DVec3 {
        let scale = eo_data::groundscale::vehicles();
        let outer = self.door.hand.as_dvec3() * scale;
        let shifts = [(0.0, 0.0), (0.08, 0.0), (-0.08, 0.0), (0.16, 0.0), (-0.16, 0.0), (0.0, -0.08), (0.1, -0.08), (-0.1, -0.08), (0.24, 0.0), (-0.24, 0.0), (0.0, -0.16)];
        let mut station = station;
        for (along, out) in shifts {
            let mark = station + DVec3::new(side * out, 0.0, along);
            if let Some(from) = self.within_reach(library, seat_height, mark, seat, side, across, outer) {
                station = mark;
                self.swing.open_from = from;
                break;
            }
        }
        // the widest check stop from which the leaning body has the pull; none: the narrowest,
        // shut at the moment the hand is nearest
        let full = self.door.opening.hinge.map_or(1.0, |h| h.1.abs().to_degrees()).max(1.0);
        let mut nearest = (f32::INFINITY, 1.0, 0.79, 0.45 * 0.0);
        for stop in CHECK_STOPS_DEG {
            let share = (stop / full).min(1.0);
            for pull in [1.0, 0.8, 0.67, 0.55] {
                self.swing.pull = pull;
                let inner = self.door.opening.transform(share).transform_point3(self.inner()).as_dvec3() * scale;
                for k in 0..=14 {
                    let c = 0.70 + 0.01 * k as f32;
                    // the usual lean, then a little more before the door is narrowed
                    let tried = [1.0, 1.25].into_iter().filter_map(|lean| Some((entry_miss(library, seat_height, station, seat, side, across, c, inner, false, lean)?, lean)));
                    let Some((m, lean)) = tried.clone().find(|t| t.0 <= ON_M).or_else(|| tried.min_by(|a, b| a.0.total_cmp(&b.0))) else { continue };
                    if m <= ON_M {
                        (self.swing.share, self.swing.close_from, self.swing.close_to) = (share, c + 0.012, (c + 0.15).min(0.965));
                        self.swing.lean = lean;
                        return station;
                    }
                    if stop == CHECK_STOPS_DEG[3] && m < nearest.0 {
                        nearest = (m, pull, c, share);
                    }
                }
            }
        }
        if nearest.0.is_finite() {
            let (_, pull, c, share) = nearest;
            (self.swing.pull, self.swing.share, self.swing.close_from, self.swing.close_to) = (pull, share, c + 0.012, (c + 0.15).min(0.965));
            return station;
        }
        self.swing.pull = 1.0;
        station
    }
}

/// One way into a car: to the seat at `at` from the mark at `station` (world), on `side`.
#[derive(Clone, Copy)]
struct Way<'a> {
    library: &'a Library,
    seat_height: f32,
    car: &'a eo_player::vehicle::Vehicle,
    world: &'a CollisionWorld,
    station: DVec3,
    at: DVec3,
    side: f64,
    across: bool,
}

enum Target {
    /// `side`: the side of the car the player gets in or out by. `across`: that side's seat is not
    /// the wheel's, and `seat` is the wheel's.
    Car { index: usize, entering: bool, seat: DVec3, seat_height: f32, station: DVec3, side: f64, route: Vec<DVec3>, length: f64,
        across: bool, cabin: Option<Box<Cabin>>,
        /// Going in across: the driver's side mark and way, for a car whose driver must come out first.
        by_driver: Option<(DVec3, Vec<DVec3>)> },
    Boat { index: usize, action: BoardingTarget, start_on_deck: bool, start: DVec3, climb: Option<Climb>, travel_time: f64, jet: bool },
    /// (`--car-openings`) Walk to a part's mark, reach for it and work it (`occupants::openings`).
    /// (`--car-pull-out`) A try at the door of a car that is not to be had: locked, or leaving.
    Try { route: Vec<DVec3>, length: f64, turn: f64 },
    Part { index: usize, part: Box<openings::Part>, route: Vec<DVec3>, length: f64, face: f64, crouch: f32 },
}

#[derive(Clone, Copy)]
struct Climb {
    edge: DVec3,
    brace: DVec3,
    outward: DVec3,
}

impl Climb {
    fn position(self, from: DVec3, to: DVec3, t: f32) -> DVec3 {
        let ease = |a, b| f64::from(occupants::smooth(a, b, t));
        let scale = eo_data::groundscale::people();
        let rise = self.edge.y + f64::from(occupants::climb::boarding_rise(t)) * scale;
        let over = from.y + (rise - from.y) * ease(0.0, 0.20);
        let across = from.lerp(self.brace, ease(0.0, 0.21)).lerp(to, f64::from(occupants::climb::crossing(t)));
        // The leading knee clears the coaming first. Lower the trailing shoe
        // onto the cockpit floor once the body is on the inboard side.
        across.with_y(over + (to.y - over) * f64::from(occupants::climb::landing(t)))
    }
}

#[derive(Clone, Copy)]
pub struct DriverFrame {
    pub body: eo_agents::GpuAgent,
    pub posture: Posture,
}

#[derive(Clone, Copy)]
struct Removal {
    body: eo_agents::GpuAgent,
    landing: DVec3,
    /// The car's datum and turn when the take began (the car is held).
    car: (DVec3, DQuat),
}

const CLEAR_DOOR_S: f64 = 1.65;

pub struct Transfer {
    driver: Option<Removal>,
    /// (`--car-pull-out`) The scripted pull of the driver, when the takeover gave one.
    pull: Option<PullOut>,
    /// The pull was given up: nothing is entered at the end.
    cancelled: bool,
    /// When a get-in was given up: from then the clip runs back to the mark.
    backed: Option<f64>,
    target: Target,
    started: u64,
    duration: f64,
    yaw: f64,
}

fn world_point(car: &eo_player::vehicle::Vehicle, world: &CollisionWorld, body: Vec3) -> DVec3 {
    car.datum(world) + car.pose(world).1 * (body.as_dvec3() * eo_data::groundscale::vehicles())
}

fn at_left(rotation: DQuat, way: DVec3) -> bool {
    (rotation.inverse() * way).x > 0.0
}

/// The hips' way between the front seats, lifted over the console by as much as the selector
/// stands above the cushion.
fn slide_point(from: DVec3, to: DVec3, rotation: DQuat, u: f32, cabin: Option<&Cabin>, seat: DVec3) -> DVec3 {
    let console = cabin.and_then(|c| c.shifter).map_or(0.15, |s| (f64::from(s.y) * eo_data::groundscale::vehicles() - seat.y - 0.05).clamp(0.05, 0.22));
    let u = f64::from(occupants::smooth(0.0, 1.0, u));
    from.lerp(to, u) + rotation * DVec3::Y * (console * (u * std::f64::consts::PI).sin())
}

/// The hand on the front door through the get-in clip at `phase` (run backwards it is the
/// get-out): the outer handle first, the inner pull to shut it.
fn door_grip(c: &Cabin, car: &eo_player::vehicle::Vehicle, world: &CollisionWorld, position: DVec3, phase: f32, mirrored: bool) -> Option<Grip> {
    let swing = c.swing;
    let outer = occupants::smooth(0.0, swing.open_from - 0.006, phase) * (1.0 - occupants::smooth(0.24, 0.32, phase));
    // on the pull before the door moves, either way the clip runs; let go with the leaf nearly home
    let let_go = c.let_go();
    let inner = occupants::smooth(swing.close_from - 0.11, swing.close_from - 0.006, phase)
        * (1.0 - occupants::smooth(let_go, let_go + 0.07, phase));
    let (mark, weight) = if outer > 0.0 { (c.door.hand, outer) } else { (c.inner(), inner) };
    let turned = c.door.opening.transform(swing.door(phase)).transform_point3(mark);
    // Travel continuously from the inside pull to the rim. Switching targets
    // halfway through release dropped the driver's hip lean in a single tick.
    if phase >= let_go && !mirrored && let Some(rim) = c.rim {
        let reach = occupants::smooth(let_go, (let_go + 0.07).min(0.99), phase);
        let at = world_point(car, world, turned.lerp(rim, reach)) - position;
        return Some(Grip { right: false, at: at.as_vec3(), weight: 1.0 - occupants::smooth(0.97, 1.0, phase),
            palm_up: false, lean: swing.lean * (1.0 - reach) });
    }
    if weight <= 0.0 {
        return None;
    }
    // the lean-out comes and goes with the hand on the pull
    let lean = if outer > 0.0 { 0.0 } else { weight * swing.lean };
    Some(Grip { right: mirrored, at: (world_point(car, world, turned) - position).as_vec3(), weight, palm_up: outer > 0.0, lean })
}

/// The front door, open to `door`, as the body at `position` must keep out of it.
fn door_keep(c: &Cabin, car: &eo_player::vehicle::Vehicle, world: &CollisionWorld, position: DVec3, door: f32, phase: f32, amount: f32) -> Option<Clear> {
    // by the handle each part keeps to its side of the leaf; in the doorway all of it is inside
    let inside = occupants::smooth(0.24, 0.36, phase);
    let past_edge = 1.0 - occupants::smooth(0.45, 0.65, phase);
    let scale = eo_data::groundscale::vehicles();
    let back = car.pose(world).1.inverse();
    let at = (back * (position - car.datum(world)) / scale).as_vec3();
    Some(Clear { leaf: c.leaf?, car: Affine3A::from_scale_rotation_translation(Vec3::splat(1.0 / scale as f32), back.as_quat(), at),
        unswing: Affine3A::from_mat4(c.door.opening.transform(door).inverse()), side: c.door.out.x.signum(), inside, past_edge, amount })
}

/// Room for a body to stand up at `station`, beside `car`'s door on the `outward` side: nothing
/// but the car itself across the way out or over the head.
fn landing_clear(world: &CollisionWorld, car: &eo_player::vehicle::Vehicle, station: DVec3, outward: DVec3) -> bool {
    let radius = eo_player::tuning::capsule::RADIUS_M;
    let outward = outward.with_y(0.0).normalize_or_zero();
    let cast = |from: DVec3, way: DVec3, length: f64| world.sphere_cast(from, way, length, radius, Character::filter(), Some(car.body)).is_none();
    [0.5, 0.9, 1.4].iter().all(|&h| cast(station - outward * 0.3 + DVec3::Y * h, outward, 0.3 + radius))
        && cast(station + DVec3::Y * 0.5, DVec3::Y, 1.0)
}

fn yaw_of(d: DVec3, fallback: f64) -> f64 {
    if d.x.hypot(d.z) > 0.001 { d.x.atan2(d.z) } else { fallback }
}

/// How far from a door's own spot its handle can still be tried, m (an arm's length).
const TRY_REACH_M: f64 = 0.9;

/// The pace over a way of `length` m, and how much of its end it slows over.
fn pace(length: f64) -> (f64, f64) {
    let jog = f64::from(occupants::smooth(0.8, 2.5, length as f32));
    (WALK_MPS + (JOG_MPS - WALK_MPS) * jog, SLOW_M * jog)
}

/// The time a way of `length` m takes.
fn walk_s(length: f64) -> f64 {
    let (v, slow) = pace(length);
    (length - slow) / v + 2.0 * slow / (v + WALK_MPS)
}

/// How far along a way of `length` m the walker is after `time` s, and how fast they go.
fn walked(time: f64, length: f64) -> (f64, f64) {
    let (v, slow) = pace(length);
    let (even, last) = ((length - slow) / v, 2.0 * slow / (v + WALK_MPS));
    if time <= even || last <= 0.0 {
        return ((time * v).min(length), v);
    }
    let u = ((time - even) / last).min(1.0);
    (length - slow + last * u * (v - 0.5 * (v - WALK_MPS) * u), v - (v - WALK_MPS) * u)
}

fn point_on_path(points: &[DVec3], mut metres: f64) -> (DVec3, DVec3) {
    for pair in points.windows(2) {
        let d = pair[1] - pair[0];
        let length = d.length();
        if length > 0.0001 && metres <= length { return (pair[0] + d * (metres / length), d); }
        metres -= length;
    }
    (*points.last().unwrap(), DVec3::ZERO)
}

pub(crate) fn clear_walk(world: &CollisionWorld, from: DVec3, to: DVec3) -> bool {
    // Shoulder clearance includes the selected car so a passenger-side approach goes around it.
    let d = to - from;
    let length = d.length();
    length < 0.001 || world.sphere_cast(from + DVec3::Y * 0.82, d / length, length,
        eo_player::tuning::capsule::RADIUS_M, Character::filter(), None).is_none()
}

fn approach(player: &Player, world: &CollisionWorld, index: usize, station: DVec3, side: f64, min: DVec3, max: DVec3) -> Option<Vec<DVec3>> {
    let car = &player.vehicles[index];
    let from = player.character.feet();
    let origin = car.datum(world);
    let rotation = car.pose(world).1;
    let local = rotation.inverse() * (from - origin);
    if local.x * side >= 0.0 && clear_walk(world, from, station) { return Some(vec![from, station]); }
    let margin = eo_player::tuning::capsule::RADIUS_M + 0.22;
    let mut best: Option<(f64, Vec<DVec3>)> = None;
    for z in [min.z - margin, max.z + margin] {
        let near = if local.x >= 0.0 { max.x + margin } else { min.x - margin };
        let far = if side > 0.0 { max.x + margin } else { min.x - margin };
        let mut route = vec![from];
        for x in [near, far] {
            if let Some(at) = player.vehicle_footing(world, index, origin + rotation * DVec3::new(x, 0.0, z))
                && route.last().unwrap().distance(at) > 0.01 { route.push(at); }
        }
        route.push(station);
        if route.windows(2).all(|p| clear_walk(world, p[0], p[1])) {
            let length = route.windows(2).map(|p| p[0].distance(p[1])).sum();
            if best.as_ref().is_none_or(|(prior, _)| length < *prior) { best = Some((length, route)); }
        }
    }
    best.map(|(_, route)| route)
}

/// The recovery platform is behind and below the personal watercraft's saddle.
fn pilot_position(boat: &DeckPose, local: DVec3, detailed: bool) -> (DVec3, Posture) {
    if boat.motor == Some(Motor::Jet) {
        // Distances between the authored aft station and the saddle crown in both trims.
        let offset = if detailed { DVec3::new(0.0, 0.375, 1.10) } else { DVec3::ZERO };
        (boat.point(local + offset), Posture::Saddle)
    } else {
        (boat.point(local), if boat.motor == Some(Motor::Auxiliary) { Posture::TakeCockpit(1.0) }
         else { Posture::Helm { fishing: boat.motor == Some(Motor::Fishing) } })
    }
}

pub fn pilot(player: &Player, world: &CollisionWorld) -> Option<Frame> {
    let Mode::Boating(i) = player.mode else { return None };
    let h = world.harbour.as_ref()?;
    let boat = h.deck_boat(&world.physics, i)?;
    let local = h.interior(i).and_then(|d| d.helm);
    let (position, posture) = pilot_position(&boat, local.unwrap_or(DVec3::Y * boat.hull.freeboard()), local.is_some());
    Some(Frame { driver: None, position, orientation: boat.rotation, posture: Some(posture), walk_metres: 0.0, walk_speed: 0.0, door: None, trying: false, part: false, side: 0.0, live: Live::default() })
}

impl Transfer {
    pub fn start(player: &Player, world: &CollisionWorld, library: &Library, drawn: Option<&str>) -> Option<Self> {
        Self::begin(player, world, library, drawn, None)
    }

    /// Into car `index`, drawn as `body`, whichever other car or boat is nearer.
    pub fn start_at(player: &Player, world: &CollisionWorld, library: &Library, body: &str, index: usize) -> Option<Self> {
        Self::begin(player, world, library, Some(body), Some(index))
    }

    fn begin(player: &Player, world: &CollisionWorld, library: &Library, drawn: Option<&str>, only: Option<usize>) -> Option<Self> {
        let from = player.character.feet();
        let started = player.ticks;
        let yaw = player.facing_yaw;
        if only.is_none() && let Some((index, action)) = player.boarding_target(world) {
            let boat = world.harbour.as_ref()?.deck_boat(&world.physics, index)?;
            let start_on_deck = player.aboard_boat(world) == Some(index) || player.mode == Mode::Boating(index);
            let start = if start_on_deck { boat.rotation.inverse() * (from - boat.position) } else { from };
            let (to, jet) = match action {
                BoardingTarget::Deck(p) => (boat.point(p), false),
                BoardingTarget::Shore(p) => (p, false),
                BoardingTarget::Helm(p) => (boat.point(p), boat.motor == Some(Motor::Jet)),
            };
            let climb = (!start_on_deck && to.y - from.y > eo_player::tuning::capsule::MAX_STEP_HEIGHT_M).then(|| {
                let local = |p| boat.rotation.inverse() * (p - boat.position);
                let mark = local(to);
                let (edge, outward) = world.harbour.as_ref().and_then(|h| h.interior(index))
                    .and_then(|d| {
                        let gate = d.boarding.iter().min_by(|a, b| a.distance_squared(mark).total_cmp(&b.distance_squared(mark)))?;
                        Some(d.boarding_edge(boat.hull, *gate))
                    }).unwrap_or_else(|| (mark, boat.hull.station_outward(mark).0));
                let mut brace = edge + outward * (f64::from(occupants::climb::BOARDING_GRIP_DEPTH) * eo_data::groundscale::people());
                let approach = (boat.point(brace) - from).with_y(0.0);
                let chest = from + DVec3::Y * 0.82;
                if (approach.length() > 0.01 && world.sphere_cast(chest, approach.normalize(), approach.length(), 0.2, Character::filter(), Some(boat.body)).is_some())
                    || world.sphere_cast(chest + approach, DVec3::Y, (boat.point(edge).y - from.y).max(0.01), 0.2, Character::filter(), Some(boat.body)).is_some() {
                    brace = local(from);
                }
                Climb { edge, brace, outward }
            });
            let underway = (from.distance(to) / 1.5).clamp(0.45, 4.0) + if climb.is_some() { 0.5 } else { 0.0 };
            let taking_helm = matches!(action, BoardingTarget::Helm(_));
            let leaving = matches!(player.mode, Mode::Boating(_)) || matches!(action, BoardingTarget::Shore(_));
            let pace = if leaving { 1.0 } else { 0.85 };
            let duration = (underway + if jet { 0.9 } else { 0.3 }) * pace;
            let travel_time = if taking_helm { underway * pace } else { duration };
            return Some(Self { driver: None, pull: None, cancelled: false, backed: None, target: Target::Boat { index, action, start_on_deck, start, climb, travel_time, jet }, started, duration, yaw });
        }
        let (index, entering) = match player.mode {
            Mode::OnFoot if player.lift.is_none() && player.aboard_boat(world).is_none() => (only.or_else(|| player.nearby_vehicle(world))?, true),
            Mode::Driving(i) => (i, false),
            _ => return None,
        };
        let car = &player.vehicles[index];
        if car.forward_speed(world).abs() > 0.5 { return None; }
        let body = drawn.unwrap_or(car.spec.config.model.body());
        let model = library.model(body)?;
        let scale = eo_data::groundscale::vehicles();
        let cabin = library.meta.driver_cabins.get(&model)?;
        let seat = DVec3::from_array(cabin.seat.map(f64::from)) * scale;
        let hinge = library.models[model as usize].driver_door;
        let driver_side = if hinge[0] < 0.0 { -1.0 } else { 1.0 };
        let (lo, hi) = (DVec3::from_array(cabin.min.map(f64::from)) * scale, DVec3::from_array(cabin.max.map(f64::from)) * scale);
        let rig = openings::on().then(|| vehicle_rig::of(library, body)).flatten();
        // a door with no handle node is stood at by its own hand point, as one with a handle is
        let handle = cabin.handle.or_else(|| rig.as_ref().and_then(|r| Cabin::of(r, driver_side)).map(|c| c.door.hand.to_array()));
        let station_at = |side: f64| {
            let edge = if side > 0.0 { hi.x } else { lo.x };
            let (x, z) = if let Some(mark) = handle {
                // the far side's handle is the driver's in a mirror
                let handle = DVec3::from_array(mark.map(f64::from)) * scale;
                let reach = eo_data::groundscale::people();
                (handle.x * side * driver_side + side * f64::from(occupants::HANDLE_STANDOFF) * reach,
                    handle.z - f64::from(occupants::HANDLE_SETBACK) * reach)
            } else {
                (edge + side * 0.46, if side * seat.x < 0.0 { f64::from(hinge[2]) * scale - 0.4 } else { seat.z + 0.10 })
            };
            let at = |x| car.datum(world) + car.pose(world).1 * DVec3::new(x, 0.0, z);
            // Only widen the stance if the capsule cannot stand by the handle.
            // A box or mirror can project beyond an inset door.
            let clear = car.spec.width * 0.5 + eo_player::tuning::capsule::RADIUS_M + 0.03;
            if (0.0..clear).contains(&(x * side)) && player.vehicle_footing(world, index, at(x)).is_none() {
                at(side * clear)
            } else {
                at(x)
            }
        };
        // (`--car-openings`) in by the side the walker stands on; out by the driver's, or across
        // when something stands against it
        let across_seat = rig.as_ref().filter(|r| r.points.seats.contains_key("FL") && r.points.seats.contains_key("FR")
            && Cabin::of(r, -driver_side).is_some());
        let local = car.pose(world).1.inverse() * (from - car.datum(world));
        let outward = |side: f64| car.pose(world).1 * (side * DVec3::X);
        let way = |side: f64| -> Option<(DVec3, Vec<DVec3>)> {
            if entering {
                let station = player.vehicle_footing(world, index, station_at(side))?;
                return Some((station, approach(player, world, index, station, side, lo, hi)?));
            }
            // getting out: a body wider than its door mark (a truck's mirrors, a box behind the
            // cab) sets the walker down a step or two farther out
            [0.0, 0.2, 0.4, 0.6].into_iter()
                .filter_map(|out| player.vehicle_footing(world, index, station_at(side) + outward(side) * out))
                .find(|&at| rig.is_none() || landing_clear(world, car, at, outward(side)))
                .map(|at| (at, vec![at]))
        };
        let near = if entering && across_seat.is_some() && local.x * driver_side < 0.0 { -driver_side } else { driver_side };
        let (side, (station, route)) = way(near).map(|w| (near, w))
            .or_else(|| across_seat.and_then(|_| way(-near).map(|w| (-near, w))))
            // no profile to cross by (an older body): the other side as it is, then behind
            .or_else(|| (!entering && rig.is_none()).then(|| {
                let behind = car.datum(world) + car.pose(world).1 * DVec3::new(0.0, 0.0, lo.z - 0.8);
                way(-near).map(|w| (-near, w))
                    .or_else(|| player.vehicle_footing(world, index, behind).map(|at| (near, (at, vec![at]))))
            }).flatten())?;
        let across = side != driver_side;
        let by_driver = (across && entering).then(|| way(driver_side)).flatten();
        let mut cabin_parts = rig.as_ref().and_then(|r| Cabin::of(r, side)).map(Box::new);
        let (mut station, mut route) = (station, route);
        if let Some(c) = cabin_parts.as_mut() {
            c.leaf = door_clear::leaf_of(library, body, &c.door.opening.node, c.door.out.x.signum());
            // the car's own frame: the mark, and the seat the body sits down on first
            let (datum, turn) = (car.datum(world), car.pose(world).1);
            let local = turn.inverse() * (station - datum);
            let near_seat = if side != driver_side { seat * DVec3::new(-1.0, 1.0, 1.0) } else { seat };
            let moved = c.time(library, cabin.seat[1], local, near_seat, side, side != driver_side);
            let way = Way { library, seat_height: cabin.seat[1], car, world, station: datum + turn * moved, at: datum + turn * near_seat, side, across: side != driver_side };
            let marked = c.mark(way);
            if marked.distance(station) > 0.01 && let Some(at) = player.vehicle_footing(world, index, marked) {
                if entering && clear_walk(world, station, at) {
                    station = at;
                    route.push(at);
                } else if !entering && landing_clear(world, car, at, outward(side)) {
                    (station, route) = (at, vec![at]);
                }
            }
        }
        let length: f64 = route.windows(2).map(|p| p[0].distance(p[1])).sum();
        let mut action_time = if entering { CAR_ENTRY_SECONDS } else { CAR_EXIT_SECONDS };
        if across { action_time += SLIDE_SECONDS; }
        if !entering && rig.is_some() { action_time += PARK_SECONDS; }
        if let Some(c) = cabin_parts.as_mut() {
            let at = car.datum(world) + car.pose(world).1 * if across { seat * DVec3::new(-1.0, 1.0, 1.0) } else { seat };
            c.keep_clear(&Way { library, seat_height: cabin.seat[1], car, world, station, at, side, across });
        }
        let target = Target::Car { index, entering, seat, seat_height: cabin.seat[1], station, side, route, length, across, cabin: cabin_parts, by_driver };
        Some(Self { driver: None, pull: None, cancelled: false, backed: None, target, started, duration: walk_s(length) + action_time, yaw })
    }

    /// (`--car-openings`) The walk to `station` on car `index` and the hand's work there, facing
    /// `look` (world, level). Returns the walk's time with it: the part's own wait.
    pub fn hand(player: &Player, world: &CollisionWorld, index: usize, station: DVec3, look: DVec3, local_side: f64,
        min: DVec3, max: DVec3, part: &openings::Part, crouch: f32) -> Option<(Self, f64)> {
        let station = player.vehicle_footing(world, index, station)?;
        let from = player.character.feet();
        let route = if clear_walk(world, from, station) { vec![from, station] }
            else { approach(player, world, index, station, local_side, min, max)? };
        let length: f64 = route.windows(2).map(|p| p[0].distance(p[1])).sum();
        let walk = walk_s(length);
        let target = Target::Part { index, part: Box::new(part.clone()), route, length, face: yaw_of(look, player.facing_yaw), crouch };
        let duration = walk + f64::from(openings::HAND_S) + PULL_SECONDS + RELEASE_SECONDS;
        Some((Self { driver: None, pull: None, cancelled: false, backed: None, target, started: player.ticks, duration, yaw: player.facing_yaw }, walk))
    }

    /// (`--car-pull-out`) Walk to `station`, face `look` and play the player's side of `take` at a
    /// door that is nobody's to open: no vehicle is taken and nothing is entered.
    pub fn try_door(player: &Player, world: &CollisionWorld, station: DVec3, look: DVec3, take: PullOut) -> Option<Self> {
        let from = player.character.feet();
        // Wedged between two cars nobody walks on, but whoever is by the door reaches it from there.
        let station = match clear_walk(world, from, station) {
            true => station,
            false if from.distance(station) < TRY_REACH_M => from,
            false => return None,
        };
        let length = from.distance(station);
        // the car's own turn, from where the script's walker faces at its start
        let turn = yaw_of(look, player.facing_yaw) - f64::from(take.at(0.0).player.yaw);
        let duration = walk_s(length) + f64::from(take.end_s());
        Some(Self { driver: None, pull: Some(take), cancelled: false, backed: None, target: Target::Try { route: vec![from, station], length, turn },
            started: player.ticks, duration, yaw: player.facing_yaw })
    }

    /// A plain get-in given up: on the way there the walker stops where they are; at the door the
    /// clip runs back, until the first foot is in.
    fn back_out(&mut self, player: &Player) -> bool {
        let Target::Car { length, entering: true, .. } = &self.target else { return false };
        let (walk, t) = (walk_s(*length), self.elapsed(player));
        if self.cancelled || self.driver.is_some() || t < SAME_PRESS_SECONDS || (t - walk) / CAR_ENTRY_SECONDS >= FOOT_IN {
            return false;
        }
        if t < walk {
            self.duration = t;
        } else {
            self.backed = Some(t);
            self.duration = t + (t - walk);
        }
        self.cancelled = true;
        true
    }

    /// (`--car-pull-out`) The player lets go: before the driver is past saving the pull runs back
    /// and nothing is entered. False when there is nothing to give up.
    pub fn cancel(&mut self, player: &Player) -> bool {
        if self.pull.is_none() {
            return self.back_out(player);
        }
        let length = match &self.target {
            Target::Car { length, entering: true, .. } | Target::Try { length, .. } => *length,
            _ => return false,
        };
        let t = (self.elapsed(player) - walk_s(length)) as f32;
        let Some(take) = self.pull.as_mut().filter(|take| !self.cancelled && t > 0.0 && t < take.commit_s()) else { return false };
        take.cancel(t);
        self.duration = walk_s(length) + f64::from(take.end_s());
        self.cancelled = true;
        true
    }

    /// Check both standing positions before the car changes hands. The player
    /// steps back from the door while the driver gets both feet on the ground. With `placed` the
    /// pull-out that follows has its own spot for them ([`Self::with_pull_out`]).
    pub fn with_driver(mut self, body: eo_agents::GpuAgent, player: &Player, world: &CollisionWorld, placed: bool) -> Option<Self> {
        // a driver is taken from the driver's side only: a walker who came to the other goes round
        if let Target::Car { entering: true, station, side, route, length, across: across @ true, cabin, by_driver, .. } = &mut self.target {
            let (mark, way) = by_driver.take()?;
            let walked: f64 = way.windows(2).map(|p| p[0].distance(p[1])).sum();
            self.duration = walk_s(walked) + CAR_ENTRY_SECONDS;
            (*station, *side, *route, *length, *across) = (mark, -*side, way, walked, false);
            // the far door's parts are not this side's
            *cabin = None;
        }
        let Target::Car {index, entering:true, station, side, ..} = self.target else {return None};
        let car = &player.vehicles[index];
        let rotation = car.pose(world).1;
        let datum = car.datum(world);
        let landing = [-1.05, 1.05].into_iter().find_map(|along| {
            let at = station + rotation * DVec3::new(side * 0.20, 0., along);
            player.vehicle_footing(world,index,at).filter(|&feet| clear_walk(world,station,feet))
        }).or(placed.then_some(station))?;
        self.driver = Some(Removal {body, landing, car: (datum, rotation)});
        self.duration += CLEAR_DOOR_S;
        Some(self)
    }

    /// (`--car-pull-out`) Play `take` from the handle on, in place of the plain change of seats.
    /// Only for a transfer that has a driver to pull (after [`Self::with_driver`]).
    pub fn with_pull_out(mut self, take: PullOut) -> Self {
        if let (Some(driver), Target::Car { length, station, .. }) = (&mut self.driver, &self.target) {
            let (datum, rotation) = driver.car;
            driver.landing = (datum + rotation * take.landing().as_dvec3()).with_y(station.y);
            self.duration = walk_s(*length) + f64::from(take.end_s());
            self.pull = Some(take);
        }
        self
    }

    pub fn driver_landing(&self) -> Option<DVec3> { self.driver.map(|d| d.landing) }

    /// (`--car-openings`) The far front door a get-in or get-out across the seats swings now:
    /// vehicle, slot, how far open.
    pub fn scripted(&self, player: &Player) -> Option<(usize, usize, f32)> {
        let Target::Car { index, entering, length, across: true, cabin: Some(c), .. } = &self.target else { return None };
        let since = self.elapsed(player).min(self.duration) - walk_s(*length);
        let clip = if *entering { CAR_ENTRY_SECONDS } else { CAR_EXIT_SECONDS };
        let t = if *entering { since / clip } else { 1.0 - (since - PARK_SECONDS - SLIDE_SECONDS) / clip };
        Some((*index, c.door.slot, c.swing.door(t.clamp(0.0, 1.0) as f32)))
    }

    pub fn expired(&self, player: &Player) -> bool { self.elapsed(player) >= self.duration }
    fn elapsed(&self, player: &Player) -> f64 { (player.ticks - self.started) as f64 * eo_player::tuning::FIXED_STEP_S }

    pub fn frame(&self, player: &Player, world: &CollisionWorld) -> Option<Frame> {
        let time = self.elapsed(player).min(self.duration);
        let mut frame = Frame { driver: None, position: DVec3::ZERO, orientation: DQuat::from_rotation_y(self.yaw),
            posture: None, walk_metres: 0.0, walk_speed: WALK_MPS, door: None, trying: false, part: false, side: 0.0, live: Live::default() };
        match &self.target {
            Target::Try { route, length, turn } => {
                let walk_time = walk_s(*length);
                let take = self.pull.as_ref()?;
                frame.trying = true;
                if time < walk_time {
                    (frame.walk_metres, frame.walk_speed) = walked(time, *length);
                    let (position, direction) = point_on_path(route, frame.walk_metres);
                    frame.position = position;
                    frame.orientation = DQuat::from_rotation_y(yaw_of(direction, self.yaw));
                } else {
                    let (first, scene) = (take.at(0.0), take.at((time - walk_time) as f32));
                    // (the scene last: the arms are solved for the one `roots` placed last)
                    let start = take.roots(&first)[0];
                    let moved = take.roots(&scene)[0] - start;
                    frame.position = *route.last()? + DQuat::from_rotation_y(*turn) * moved.as_dvec3();
                    frame.orientation = DQuat::from_rotation_y(turn + f64::from(scene.player.yaw));
                    frame.posture = Some(Posture::car_entry(scene.player_entry, 0.46));
                    frame.walk_speed = 0.0;
                }
            }
            Target::Part { index, part, route, length, face, crouch } => {
                frame.part = true;
                let walk_time = walk_s(*length);
                let facing = DQuat::from_rotation_y(*face);
                if time < walk_time {
                    (frame.walk_metres, frame.walk_speed) = walked(time, *length);
                    let (position, direction) = point_on_path(route, frame.walk_metres);
                    frame.position = position;
                    let look = DQuat::from_rotation_y(yaw_of(direction, self.yaw));
                    let turn = occupants::smooth(0.0, 0.38, (length - frame.walk_metres) as f32);
                    frame.orientation = facing.slerp(look, f64::from(turn));
                } else {
                    let t = (time - walk_time) as f32;
                    let hand = openings::HAND_S;
                    let held = hand + PULL_SECONDS as f32;
                    let reach = occupants::smooth(0.0, hand, t) * (1.0 - occupants::smooth(held, held + RELEASE_SECONDS as f32, t));
                    frame.position = *route.last()?;
                    frame.orientation = facing;
                    frame.walk_speed = 0.0;
                    // standing, the right hand on the part wherever it now is
                    frame.posture = Some(Posture::Entry(0.0));
                    let car = player.vehicles.get(*index)?;
                    let at = openings::live().cars.get(index).and_then(|c| c.parts.iter().find(|(p, _)| p.slot == part.slot).map(|(_, s)| s.t));
                    let at = world_point(car, world, part.hand_at(at.unwrap_or(0.0)));
                    frame.live.grip = Some(Grip { right: true, at: (at - frame.position).as_vec3(), weight: reach, palm_up: true, lean: 0.0 });
                    frame.live.crouch = crouch * reach;
                }
            }
            Target::Car { index, entering, seat, seat_height, station, side, route, length, across, cabin, .. } => {
                frame.side = *side;
                let car = player.vehicles.get(*index)?;
                let rotation = car.pose(world).1;
                let wheel = car.datum(world) + rotation * *seat;
                // the seat on the side the player uses
                let at = if *across { car.datum(world) + rotation * (*seat * DVec3::new(-1.0, 1.0, 1.0)) } else { wheel };
                let walk_time = walk_s(*length);
                let door_facing = rotation * DQuat::from_rotation_y(-side * std::f64::consts::FRAC_PI_2);
                let approach_facing = |time: f64, remaining: f64, direction: DVec3| {
                    let look = DQuat::from_rotation_y(self.yaw).slerp(DQuat::from_rotation_y(yaw_of(direction, self.yaw)),
                        f64::from(occupants::smooth(0.0, 0.16, time as f32)));
                    let turn = occupants::smooth(0.0, 0.22, time as f32) * (1.0 - occupants::smooth(0.0, 0.38, remaining as f32));
                    look.slerp(door_facing, f64::from(turn))
                };
                if time < walk_time {
                    (frame.walk_metres, frame.walk_speed) = walked(time, *length);
                    let (position, direction) = point_on_path(route, frame.walk_metres);
                    frame.position = position;
                    frame.orientation = approach_facing(time, length - frame.walk_metres, direction);
                } else {
                    if let Some(take) = &self.pull {
                        let scene = take.at((time - walk_time) as f32);
                        let [me, them] = take.roots(&scene).map(|p| car.datum(world) + rotation * p.as_dvec3());
                        let turned = |yaw: f32| rotation * DQuat::from_rotation_y(f64::from(yaw));
                        frame.position = me;
                        frame.orientation = turned(scene.player.yaw);
                        frame.posture = Some(Posture::car_entry(scene.player_entry, *seat_height));
                        frame.walk_speed = 0.0;
                        frame.door = Some((*index, scene.door));
                        // (`--car-openings`) once the player is in the doorway the door is theirs: it stands
                        // at their check stop and shuts with their hand on the pull, as on any way in
                        if let Some(c) = cabin.as_ref() {
                            let phase = scene.player_entry;
                            let door = if phase > 0.5 { if phase < c.swing.close_from { c.swing.share } else { c.swing.door(phase) } }
                                else { scene.door.min(c.swing.share) };
                            frame.door = Some((*index, door));
                            if phase > 0.5 {
                                frame.live.grip = door_grip(c, car, world, frame.position, phase, false);
                                frame.live.give = c.give(rotation, phase);
                            }
                        }
                        // the driver is their own again as soon as they have their balance
                        if (time - walk_time) < f64::from(take.driver_free_s()) && time < self.duration && let Some(driver) = self.driver {
                            let mut body = driver.body;
                            body.pos = them.as_vec3().to_array();
                            body.rot = (rotation * scene.driver_turn().as_dquat()).as_quat().to_array();
                            frame.driver = Some(DriverFrame { body, posture: Posture::car_entry(scene.driver_entry, *seat_height) });
                        }
                        return Some(frame);
                    }
                    let extra = if self.driver.is_some() { CLEAR_DOOR_S } else { 0.0 };
                    let slide = if *across { SLIDE_SECONDS } else { 0.0 };
                    let park = if !*entering && cabin.is_some() { PARK_SECONDS } else { 0.0 };
                    let clip = self.duration - walk_time - extra - slide - park;
                    let since = self.backed.map_or(time, |at| if time > at { 2.0 * at - time } else { time }) - walk_time;
                    // getting out: P, then across, then the door
                    if !*entering && since < park + slide {
                        frame.walk_speed = 0.0;
                        frame.posture = Some(Posture::car_entry(1.0, *seat_height));
                        frame.orientation = rotation;
                        if since < park {
                            frame.position = wheel;
                            let u = (since / park) as f32;
                            let weight = occupants::smooth(0.0, 0.5, u) * (1.0 - occupants::smooth(0.7, 1.0, u));
                            frame.live.grip = cabin.as_ref().and_then(|c| c.shifter).map(|p| Grip { right: true,
                                at: (world_point(car, world, p) - wheel).as_vec3(), weight, palm_up: false, lean: 0.0 });
                        } else {
                            let u = ((since - park) / slide) as f32;
                            frame.position = slide_point(wheel, at, rotation, u, cabin.as_deref(), *seat);
                            frame.live.slide = Some((u, at_left(rotation, at - wheel)));
                        }
                        return Some(frame);
                    }
                    let t = ((since - extra - park - if *entering { 0.0 } else { slide }) / clip).clamp(0.0, 1.0) as f32;
                    // The door stays open between the two people.
                    let phase = if self.driver.is_some() { 0.32 + 0.68 * t } else if *entering { t } else { 1.0 - t };
                    let body = cabin.as_ref().map_or(phase, |c| c.body_phase(phase));
                    frame.posture = Some(Posture::car_entry(body, *seat_height));
                    frame.walk_speed = 0.0;
                    let facing;
                    (frame.position, facing, frame.live) = cabin.as_ref().map_or_else(|| {
                        let (datum, back) = (car.datum(world), rotation.inverse());
                        let (root, turned) = entry_root(back * (*station - datum), back * (at - datum), *side, body);
                        (datum + rotation * root, rotation * turned, Live::default())
                    }, |c| c.way(car, world, *station, at, *side, *across, phase));
                    let last_step = route.iter().rev().nth(1).map_or(DVec3::ZERO, |p| *station - *p);
                    frame.orientation = if *entering { approach_facing(walk_time, 0.0, last_step).slerp(facing, f64::from(occupants::smooth(0.0, 0.16, t))) } else { facing };
                    // the driver's door swings by the car's own leaf; the far one by its opening
                    let swing = cabin.as_ref().map_or_else(Swing::default, |c| c.swing);
                    frame.door = (!*across).then(|| (*index, if cabin.is_some() { swing.door(phase) } else { occupants::door_fraction(phase) }));
                    let slid = since - extra - clip;
                    if *entering && *across && slid > 0.0 {
                        let u = (slid / slide).clamp(0.0, 1.0) as f32;
                        frame.position = slide_point(at, wheel, rotation, u, cabin.as_deref(), *seat);
                        frame.posture = Some(Posture::car_entry(1.0, *seat_height));
                        frame.orientation = rotation;
                        frame.live = Live { slide: Some((u, at_left(rotation, wheel - at))), ..Default::default() };
                    }
                }
                if let Some(driver) = self.driver {
                    let u = ((time-walk_time)/CLEAR_DOOR_S).clamp(0.0,1.0) as f32;
                    let ease = |a,b| f64::from(occupants::smooth(a,b,u));
                    if u < 1.0 {
                        let phase = 1.0 - occupants::smooth(0.10,0.85,u);
                        let sit = occupants::settling(phase);
                        let mut body = driver.body;
                        let foot = station.lerp(driver.landing, ease(0.36,0.95));
                        let root = foot.lerp(at, f64::from(sit)) + rotation * occupants::sill_offset(sit).as_dvec3() * f64::from(body.scale);
                        body.pos = root.as_vec3().to_array();
                        let look = yaw_of(*station - driver.landing, self.yaw);
                        body.rot = rotation.slerp(door_facing, 1.0-f64::from(sit))
                            .slerp(DQuat::from_rotation_y(look),ease(0.70,1.0)).as_quat().to_array();
                        frame.driver = Some(DriverFrame {body, posture:Posture::car_entry(phase,*seat_height)});
                        if time >= walk_time {
                            let reach = occupants::smooth(0.0,0.28,u);
                            let lean = ease(0.18,0.42)*(1.0-ease(0.42,0.75));
                            let back = ease(0.33,0.62)*(1.0-ease(0.74,1.0));
                            frame.position = *station + rotation * DVec3::new(-side*0.15*lean,0.,0.)
                                + (*station-driver.landing) * (back*0.42);
                            frame.posture = Some(Posture::car_entry(0.32*reach + 0.055*lean as f32,*seat_height));
                            frame.live.give = None;
                            frame.door = Some((*index, occupants::door_fraction(0.32*reach)));
                            frame.orientation = door_facing;
                        }
                    }
                }
            }
            Target::Boat { index, action, start_on_deck, start, climb, travel_time, jet } => {
                let harbour = world.harbour.as_ref()?;
                let boat = harbour.deck_boat(&world.physics, *index)?;
                let from = if *start_on_deck { boat.point(*start) } else { *start };
                let to = match *action { BoardingTarget::Shore(p) => p, BoardingTarget::Deck(p) | BoardingTarget::Helm(p) => boat.point(p) };
                let u = (time / travel_time).clamp(0.0, 1.0);
                let walk = f64::from(occupants::smooth(0.0, 1.0, u as f32));
                frame.position = if let Some(climb) = climb {
                    frame.posture = Some(Posture::Climb(u as f32));
                    let local = |p| boat.rotation.inverse() * (p - boat.position);
                    boat.point(climb.position(local(from), local(to), u as f32))
                } else { from.lerp(to, walk) };
                frame.walk_metres = walk * from.distance(to);
                frame.walk_speed = 6.0 * u * (1.0-u) * from.distance(to) / travel_time;
                let direction = yaw_of(climb.map_or(to - from, |c| boat.rotation * -c.outward), self.yaw);
                frame.orientation = frame.orientation.slerp(DQuat::from_rotation_y(direction), (time / 0.16).min(1.0));
                if let BoardingTarget::Helm(p) = *action {
                    // A walker can reach on the last step. A swimmer needs both
                    // hands on the platform until the climb is complete.
                    let reach_start = if climb.is_some() { *travel_time } else { (travel_time - 0.17).max(0.0) };
                    let t = ((time - reach_start) / (self.duration - reach_start)).clamp(0.0, 1.0);
                    let (end, _) = pilot_position(&boat, p, harbour.interior(*index).is_some());
                    frame.position = frame.position.lerp(end, t * t * (3.0 - 2.0 * t));
                    frame.orientation = frame.orientation.slerp(boat.rotation, t);
                    if t > 0.0 {
                        frame.posture = Some(if *jet { Posture::TakeSaddle(t as f32) }
                            else if boat.motor == Some(Motor::Auxiliary) { Posture::TakeCockpit(t as f32) }
                            else { Posture::TakeHelm { fishing: boat.motor == Some(Motor::Fishing), progress: t as f32 } });
                    }
                }
            }
        }
        Some(frame)
    }

    pub fn finish(&self, player: &mut Player, world: &mut CollisionWorld) {
        // given up, or never to be had: the walker stays where the body is
        if self.cancelled || matches!(self.target, Target::Try { .. }) {
            if let Some(last) = self.frame(player, world) {
                player.character.teleport_feet(last.position.with_y(player.character.feet().y));
                player.facing_yaw = yaw_of(last.orientation * DVec3::Z, self.yaw);
            }
            return;
        }
        match self.target {
            Target::Try { .. } => {}
            Target::Part { ref route, face, .. } => {
                // the body is drawn at the mark: leave the walker there
                if let Some(at) = route.last() { player.character.teleport_feet(*at); }
                player.facing_yaw = face;
            }
            Target::Boat { index, action, .. } => {
                let last = self.frame(player, world);
                if player.finish_boarding(world, index, action) && player.mode == Mode::OnFoot && let Some(last) = last {
                    player.facing_yaw = yaw_of(last.orientation * DVec3::Z, self.yaw);
                }
            }
            Target::Car { index, entering, station, side, .. } => {
                if entering {
                    player.finish_entry(world, index);
                } else if let Some(car) = player.vehicles.get(index) {
                    let facing = car.pose(world).1 * (-side * DVec3::X);
                    player.exit_vehicle_at(world, index, station, yaw_of(facing, self.yaw));
                }
            }
        }
    }
}

pub fn hold() -> StepInput { StepInput { throttle: 1.0, brake: 1.0, handbrake: true, ..Default::default() } }

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::library::CookOptions;
    use eo_agents::occupants::door_clear::Leaf;
    use eo_player::{BuildingSet, GroundProvider, vehicle::{VehicleConfig, VehicleModel}};
    use std::sync::Arc;

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
    }

    #[test]
    fn swimmer_clears_the_yacht_side_before_lowering_into_the_cockpit() {
        use eo_agents::{GpuAgent, pose_edit::joint, rig::joint_at};
        use eo_player::harbour::Hull;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let bodies = eo_props::boats::load_bodies(&repo).unwrap();
        let i = bodies.iter().position(|body| body.name == "motorYacht-a").unwrap();
        let body = &bodies[i];
        let hull = Hull { loa: body.loa, beam: body.beam, mass_kg: body.mass_kg };
        let decks = crate::boat_interiors::read(&repo).unwrap();
        let interior = &decks[i].layout;
        let gate = interior.boarding[0];
        let (edge, outward) = interior.boarding_edge(hull, gate);
        assert!((1.30..1.44).contains(&edge.y) && (-2.10..-1.99).contains(&edge.x), "authored yacht coaming at {edge:?}");
        let scale = eo_data::groundscale::people();
        let climb = Climb { edge, outward, brace: edge + outward * (f64::from(occupants::climb::BOARDING_GRIP_DEPTH) * scale) };
        let from = (gate + outward * 1.20).with_y(-0.40);
        let Some(lib) = crate::corridor_life::test_residents(&repo,
            CookOptions { vehicle_poses: true, ..Default::default() }) else { return };
        let yaw = yaw_of(-outward, 0.0);
        let mut person = GpuAgent { model: lib.meta.player_model, rot: glam::Quat::from_rotation_y(yaw as f32).to_array(), scale: lib.meta.model_scale(lib.meta.player_model) as f32, ..Default::default() };
        let mut lowest_crossing = (f64::INFINITY, 0, "");
        let (mut supported, mut longest_support) = (0, 0);
        for tick in 0..=103 {
            let t = tick as f32 / 103.0;
            person.pos = climb.position(from, gate, t).as_vec3().to_array();
            assert!(Posture::Climb(t).apply(&lib, &mut person));
            for toe in ["Bip01 L Toe0", "Bip01 R Toe0"] {
                let shoe = joint_at(&lib, &person, joint(toe)).unwrap().as_dvec3();
                let from_edge = (shoe - edge).dot(outward);
                if from_edge.abs() < 0.09 && shoe.y < lowest_crossing.0 { lowest_crossing = (shoe.y, tick, toe); }
                if toe == "Bip01 L Toe0" {
                    // Toe0 sits just above the shoe sole in the rig.
                    let planted = from_edge.abs() < 0.095 && (edge.y - 0.015..=edge.y + 0.11).contains(&shoe.y);
                    supported = if planted { supported + 1 } else { 0 };
                    longest_support = longest_support.max(supported);
                }
            }
        }
        assert!(lowest_crossing.0.is_finite() && lowest_crossing.0 >= edge.y - 0.015,
            "lowest crossing {lowest_crossing:?}, coaming {edge:?}");
        assert!(longest_support >= 6, "the lead shoe must bear weight on the coaming, longest contact {longest_support} ticks");
        assert!(climb.position(from, gate, 1.0).abs_diff_eq(gate, 0.001));
    }

    /// The bodies the game draws today: `CookOptions::default()` loads the old ones.
    fn new_cars() -> CookOptions {
        CookOptions { vehicle_poses: true, fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true, sf_city_bus: true, ..Default::default() }
    }

    /// A test that measures a car says which folder its body came from, so it never slips back.
    fn assert_new(lib: &Library, body: &str, folder: &str) {
        let url = lib.meta.vehicle_lods.get(body).and_then(|l| l.first()).map(|l| l.url.clone()).unwrap_or_default();
        assert!(url.contains(folder), "{body} is {url:?}, not from {folder}");
    }

    /// The way to a door: near it a walk, from some steps off a jog that slows before the door; the
    /// walker is at the end when its time is up, and never goes back.
    #[test]
    fn the_way_to_a_door_is_jogged_from_some_steps_off() {
        for length in [0.05, 0.6, 1.0, 1.8, 2.5, 4.0, 9.0] {
            let (end, mut last) = (walk_s(length), 0.0);
            for k in 0..=200 {
                let (at, speed) = walked(end * f64::from(k) / 200.0, length);
                assert!(at >= last - 1e-9 && (WALK_MPS - 1e-9..=JOG_MPS + 1e-9).contains(&speed), "{length}: {at} at {speed}");
                last = at;
            }
            assert!((last - length).abs() < 1e-6, "{length}: ends at {last}");
        }
        assert!((walk_s(0.6) - 0.6 / WALK_MPS).abs() < 1e-9 && walk_s(4.0) < 1.6);
    }

    // A play-look parse in another test enables the passenger door for the whole
    // process. Run each transfer from its own launch state, as in the game.
    fn boarding_test(name: &str, check: impl FnOnce()) {
        crate::switch_census::isolated_test(&format!("boarding::tests::{name}"), check);
    }

    /// (`--car-openings`) A sedan and a van: in from the passenger's side across the seats, and out
    /// across them again when something stands against the driver's door. The hand takes the
    /// handle within 3 cm on both sides.
    #[test]
    fn either_side_in_and_out_with_the_hand_on_the_handle() {
        boarding_test("either_side_in_and_out_with_the_hand_on_the_handle", check_either_side);
    }

    fn check_either_side() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let _doors = crate::drive_switches::test_openings(true);
        let lib = eo_agents::game_people::library(&repo, new_cars()).unwrap();
        assert_new(&lib, "sedan", "fleet-v5/");
        assert_new(&lib, "deliveryVan", "studio-cars/");
        for model in [VehicleModel::Sedan, VehicleModel::DeliveryVan] {
            let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
            world.load_blocking(DVec3::ZERO, 60.0);
            let mut player = Player::new(DVec3::new(-2.0, 0.0, 0.05), 0.0);
            let config = VehicleConfig { model, ..Default::default() };
            let index = player.spawn_vehicle_with_config(&mut world, config, DVec3::ZERO, 0.0);
            for _ in 0..75 { player.fixed_step(&mut world, &StepInput::default()); }
            let entry = Transfer::start(&player, &world, &lib, None).unwrap();
            let Target::Car { across, station, side, length, ref cabin, .. } = entry.target else { panic!() };
            assert!(across && side < 0.0 && station.x < 0.0, "{model:?} comes in on the passenger's side");
            assert!(cabin.is_some());
            let (mut farthest_door, mut handle_held) = (0.0_f32, false);
            let rig = lib.player_live_rig.as_ref().unwrap();
            let walk = walk_s(length);
            while !entry.expired(&player) {
                player.fixed_step(&mut world, &hold());
                if let Some((_, _, t)) = entry.scripted(&player) { farthest_door = farthest_door.max(t); }
                let frame = entry.frame(&player, &world).unwrap();
                let phase = ((entry.elapsed(&player) - walk) / CAR_ENTRY_SECONDS) as f32;
                if (0.08..0.12).contains(&phase) && let Some(grip) = frame.live.grip {
                    assert!(frame.live.mirrored && grip.right);
                    let mesh = &lib.meshes[lib.models[lib.meta.player_model as usize].meshes[0] as usize];
                    let mut person = eo_agents::GpuAgent { model: lib.meta.player_model, ..Default::default() };
                    assert!(frame.posture.unwrap().apply(&lib, &mut person));
                    let mut pose = transfer_pose::mirror(&eo_agents::pose_pool::sample_baked_slot(&lib, mesh.pad[0] as usize,
                        mesh.pad[1] as usize, person.clip as usize, person.clip_phase, &rig.bind));
                    let target = frame.orientation.as_quat().inverse() * grip.at / eo_data::groundscale::people() as f32;
                    let (held, miss) = transfer_pose::take(&mut pose, grip.right, target, 1.0, grip.palm_up);
                    assert!(miss < 0.03 && held > 0.99, "{model:?} phase {phase}: {miss} m short of the handle");
                    handle_held = true;
                }
            }
            // the leaf stands only as far open as a hand from the seat can shut it again (`Swing::share`)
            assert!(handle_held && farthest_door >= 0.44, "{model:?} {farthest_door}");
            entry.finish(&mut player, &mut world);
            assert_eq!(player.mode, Mode::Driving(index));
            // out by the driver's door when it is free
            let free = Transfer::start(&player, &world, &lib, None).unwrap();
            assert!(matches!(free.target, Target::Car { across: false, .. }), "{model:?}");
            // a car parked against the driver's side: out across the seats
            player.spawn_vehicle_with_config(&mut world, config, DVec3::new(2.45, 0.0, 0.0), 0.0);
            for _ in 0..75 { player.fixed_step(&mut world, &hold()); }
            let exit = Transfer::start(&player, &world, &lib, None).unwrap_or_else(|| panic!("{model:?} has the other door"));
            let Target::Car { across, station, .. } = exit.target else { panic!() };
            assert!(across && station.x < 0.0, "{model:?} leaves on the passenger's side");
            while !exit.expired(&player) { player.fixed_step(&mut world, &hold()); }
            exit.finish(&mut player, &mut world);
            assert_eq!(player.mode, Mode::OnFoot);
            assert!(player.character.feet().x < -0.8, "{model:?} {}", player.character.feet());
        }
    }

    fn moved_most(most: f32, moved: &[Vec3]) -> f32 {
        moved.iter().fold(most, |m, v| m.max(v.length()))
    }

    /// Palm to handle at contact and when the door first moves, and the times of a get-in, on the
    /// drawn skeleton (printed; board/REFERENCES.md holds the numbers).
    #[test]
    fn contacts_and_timing_measured() {
        boarding_test("contacts_and_timing_measured", check_contacts_and_timing);
    }

    fn check_contacts_and_timing() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let _doors = crate::drive_switches::test_openings(true);
        let lib = eo_agents::game_people::library(&repo, new_cars()).unwrap();
        assert_new(&lib, "sedan", "fleet-v5/");
        assert_new(&lib, "deliveryVan", "studio-cars/");
        let rig = lib.player_live_rig.as_ref().unwrap();
        let mesh = &lib.meshes[lib.models[lib.meta.player_model as usize].meshes[0] as usize];
        let person_scale = eo_data::groundscale::people() as f32;
        // the wrist solver's miss with the hand fully there, else the drawn palm to the point
        let measure = |posture: Posture, mirrored: bool, right: bool, target: Vec3, weight: f32, palm_up: bool, lean: f32, turned: f32| {
            let mut person = eo_agents::GpuAgent { model: lib.meta.player_model, ..Default::default() };
            assert!(posture.apply(&lib, &mut person));
            let mut pose = eo_agents::pose_pool::sample_baked_slot(&lib, mesh.pad[0] as usize, mesh.pad[1] as usize, person.clip as usize, person.clip_phase, &rig.bind);
            if mirrored { pose = transfer_pose::mirror(&pose); }
            if turned != 0.0 { transfer_pose::turn(&mut pose, turned); }
            if lean > 0.0 { transfer_pose::lean_out(&mut pose, target, lean); }
            let (held, miss) = transfer_pose::take(&mut pose, right, target, weight, palm_up);
            let (hand, middle) = if right { (eo_agents::pose_pool::J_R_HAND, eo_agents::pose_pool::J_R_FINGER2) } else { (eo_agents::pose_pool::J_L_HAND, eo_agents::pose_pool::J_L_FINGER2) };
            let d = if held >= 0.999 { miss } else { pose.pos[hand].lerp(pose.pos[middle], 0.65).distance(target) };
            d * person_scale * 100.0
        };
        const BODIES: [(&str, VehicleModel); 5] = [("sedan", VehicleModel::Sedan), ("sedanLuxe", VehicleModel::Sedan), ("wagon", VehicleModel::Sedan),
            ("deliveryVan", VehicleModel::DeliveryVan), ("patrolSedan", VehicleModel::Sedan)];
        // every part that goes into the car by more than 2 cm, with where in the clip
        let mut through = Vec::new();
        for (body, model) in BODIES {
            eprintln!("MEASURE {body} from {:?}", lib.meta.vehicle_lods.get(body).and_then(|l| l.first()).map(|l| &l.url));
            for start_x in [2.0, -2.0] {
                let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
                world.load_blocking(DVec3::ZERO, 60.0);
                let mut player = Player::new(DVec3::new(start_x, 0.0, 0.05), 0.0);
                let index = player.spawn_vehicle_with_config(&mut world, VehicleConfig { model, ..Default::default() }, DVec3::ZERO, 0.0);
                for _ in 0..75 { player.fixed_step(&mut world, &StepInput::default()); }
                // in, then out again by the wheel's own door
                for out in [false, true] {
                let start_x = format!("{start_x}{}", if out { " and out" } else { "" });
                let Some(entry) = Transfer::start(&player, &world, &lib, Some(body)) else { eprintln!("MEASURE {body} from x {start_x}: NO WAY IN"); continue };
                let Target::Car { length, .. } = entry.target else { panic!() };
                let walk = walk_s(length);
                let (mut first_door, mut touched, mut open, mut shut) = (None, None, None, None);
                let (mut peak, mut close_start, mut open_seen) = (0.0_f32, None, false);
                // the least room between the body and the leaf and its rear jamb, hips and shoulders
                // [hips, shoulders] against [the leaf, the jamb behind it]
                let mut room = [[f32::INFINITY; 2]; 4];
                // the phase at which each is at its least
                let mut when = [[0.0_f32; 2]; 4];
                // and where the joint was then: in the shut leaf's frame (x outward), the door's share, the grip
                let mut at_worst = [[(Vec3::ZERO, 0.0_f32, 0.0_f32); 2]; 4];
                let mut before: Option<Vec<Vec3>> = None;
                let (mut went, mut faster): (Option<[[Vec3; eo_agents::pose_pool::LIVE_POSE_JOINTS]; 2]>, _) = (None, (0.0_f32, 0, 0.0_f32));
                let (mut knees, mut snap): (Option<[DVec3; 2]>, _) = (None, (0.0_f32, 0.0_f32));
                let (mut jump, mut most, mut worst_us) = ((0.0_f32, 0, 0.0_f32), 0.0_f32, 0.0_f64);
                let Target::Car { cabin: Some(ref parts), station, side, .. } = entry.target else { panic!() };
                let side_x = parts.door.out.x.signum();
                let lod = &lib.meta.vehicle_lods[body][0];
                let bytes = eo_agents::catalog::read_verified(&repo, &lod.asset()).unwrap();
                let tris = Leaf::of(&vehicle_rig::Model::read(&bytes).unwrap(), &parts.door.opening.node, side_x).unwrap();
                eprintln!("MEASURE {body} from x {start_x}: leaf bounds {:.2?}, hinge {:.2?}, hand {:.2?}", parts.door.opening.bounds, parts.door.opening.hinge, parts.door.hand);
                while !entry.expired(&player) {
                    player.fixed_step(&mut world, &hold());
                    let t = entry.elapsed(&player) - walk - if out { PARK_SECONDS } else { 0.0 };
                    let Some(frame) = entry.frame(&player, &world) else { continue };
                    let door = entry.scripted(&player).map(|s| s.2).or(frame.door.map(|d| d.1)).unwrap_or(0.0);
                    if let Some(posture) = frame.posture && (0.0..=CAR_ENTRY_SECONDS).contains(&t) {
                        // the body as it is drawn: every live change, the reach too
                        let mut pose = transfer_pose::sample(&lib, posture).unwrap();
                        transfer_pose::change(&mut pose, frame.orientation.as_quat(), person_scale, &frame.live);
                        // the clearance alone: the same body with no door to keep out of
                        let mut free = transfer_pose::sample(&lib, posture).unwrap();
                        transfer_pose::change(&mut free, frame.orientation.as_quat(), person_scale, &Live { give: None, ..frame.live });
                        let moved: Vec<Vec3> = (0..eo_agents::pose_pool::LIVE_POSE_JOINTS).map(|j| frame.orientation.as_quat() * (pose.pos[j] - free.pos[j]) * person_scale).collect();
                        let both = [&pose, &free].map(|p| p.pos.map(|at| frame.position.as_vec3() + frame.orientation.as_quat() * at * person_scale));
                        if let Some([drawn, bare]) = &went {
                            for j in 0..eo_agents::pose_pool::LIVE_POSE_JOINTS {
                                let more = both[0][j].distance(drawn[j]) - both[1][j].distance(bare[j]);
                                if more > faster.0 { faster = (more, j, (t / CAR_ENTRY_SECONDS) as f32); }
                            }
                        }
                        went = Some(both);
                        if let Some(last) = &before {
                            for (j, (now, then)) in moved.iter().zip(last).enumerate() {
                                if now.distance(*then) > jump.0 {
                                    jump = (now.distance(*then), j, (t / CAR_ENTRY_SECONDS) as f32);
                                }
                            }
                        }
                        before = Some(moved);
                        // and the body as drawn: a knee that swings round is seen
                        let car = &player.vehicles[index];
                        let drawn = [48, 52].map(|j| car.pose(&world).1.inverse() * (frame.position + frame.orientation * (pose.pos[j] * person_scale).as_dvec3() - car.datum(&world)));
                        if let Some(last) = knees {
                            for (now, then) in drawn.iter().zip(last) {
                                let d = now.distance(then) as f32;
                                if d > snap.0 { snap = (d, (t / CAR_ENTRY_SECONDS) as f32); }
                            }
                        }
                        knees = Some(drawn);
                        most = moved_most(most, before.as_deref().unwrap());
                        let timed = transfer_pose::sample(&lib, posture).unwrap();
                        let start = std::time::Instant::now();
                        for _ in 0..100 {
                            let mut p = timed.clone();
                            transfer_pose::change(std::hint::black_box(&mut p), frame.orientation.as_quat(), person_scale, std::hint::black_box(&frame.live));
                            std::hint::black_box(&p);
                        }
                        worst_us = worst_us.max(start.elapsed().as_secs_f64() * 1e4);
                        let car = &player.vehicles[index];
                        let (datum, turn) = (car.datum(&world), car.pose(&world).1);
                        let scale = eo_data::groundscale::vehicles() as f32;
                        let leaf = parts.door.opening.transform(door).inverse();
                        // the leaf as built (its own bounds; the solids' box is generous), its jamb behind it
                        use eo_agents::pose_pool as pp;
                        // (joint, radius, row: hips, shoulders, elbows, hands; the right arm's hand)
                        for (joint, radius, row, right) in [(pp::J_L_THIGH, 0.09, 0, false), (pp::J_R_THIGH, 0.09, 0, true),
                            (pp::J_L_UARM, 0.07, 1, false), (pp::J_R_UARM, 0.07, 1, true), (pp::J_L_FARM, 0.05, 2, false), (pp::J_R_FARM, 0.05, 2, true),
                            (pp::J_L_HAND, 0.04, 3, false), (pp::J_R_HAND, 0.04, 3, true)] {
                            // the hand that holds a handle lies on the leaf by right
                            if row == 3 && frame.live.grip.is_some_and(|g| g.weight > 0.0 && g.right == right && (g.palm_up || g.lean > 0.0)) {
                                continue;
                            }
                            let world_at = frame.position + frame.orientation * (pose.pos[joint] * person_scale).as_dvec3();
                            let body = (turn.inverse() * (world_at - datum)).as_vec3() / scale;
                            // to the swung leaf, taken back to where it was built
                            let own = leaf.transform_point3(body);
                            let outward = |v: Vec3| Vec3::new(v.x * side_x, v.y, v.z);
                            let skin = tris.gap(outward(own), 0.2);
                            // the jamb behind the door: the body from 10 to 4 cm inside the skin, at
                            // the leaf's rear edge; an arm can also trail back into the rear door
                            let back = if row >= 2 { 0.9 } else { 0.08 };
                            let at = outward(body);
                            let jamb = tris.rear_skin(at.y).map_or(f32::INFINITY, |(skin, rear)| {
                                let (lo, hi) = (Vec3::new(skin - 0.1, at.y - 1.0, rear - back), Vec3::new(skin - 0.04, at.y + 1.0, rear));
                                let out = at.distance(at.clamp(lo, hi));
                                if out > 0.0 { out } else { -(at - lo).min(hi - at).min_element() }
                            });
                            for (k, d) in [skin, jamb].into_iter().enumerate() {
                                if (d - radius) * 100.0 < room[row][k] {
                                    (room[row][k], when[row][k]) = ((d - radius) * 100.0, (t / CAR_ENTRY_SECONDS) as f32);
                                    at_worst[row][k] = (outward(if k == 0 { own } else { body }), door, frame.live.grip.map_or(0.0, |g| g.weight));
                                }
                            }
                        }
                        let _ = (station, side);
                    }
                    let d = frame.live.grip.zip(frame.posture).map(|(g, p)| {
                        let target = frame.orientation.as_quat().inverse() * g.at / person_scale;
                        (measure(p, frame.live.mirrored, g.right, target, g.weight, g.palm_up, g.lean, frame.live.turn), g.weight)
                    });
                    if t < 0.6 && touched.is_none() && d.is_some_and(|(d, w)| w > 0.9 && d <= 4.0) { touched = Some((t, d.unwrap().0)); }
                    if door > 0.001 && first_door.is_none() { first_door = Some((t, d.map(|d| d.0))); }
                    if door > 0.4 && open.is_none() { open = Some(t); }
                    if open_seen && door < 0.001 && shut.is_none() { shut = Some(t); }
                    if open_seen && door < peak - 0.001 && close_start.is_none() { close_start = Some((t, d.map(|d| d.0))); }
                    peak = peak.max(door);
                    open_seen = open_seen || (peak > 0.3 && t > 0.6);
                }
                eprintln!("MEASURE {body} from x {start_x}: walk {walk:.2} s; outer contact {touched:?}; door first moves {first_door:?}; open {open:?}; shut {shut:?}; closing starts (s, palm cm) {close_start:?}; door share {peak:.2} = {:.0} deg; room cm: hips leaf {:.1} jamb {:.1}, shoulders leaf {:.1} jamb {:.1} (at phase {when:.2?}); total {:.2}", peak * parts.door.opening.hinge.map_or(0.0, |h| h.1.abs().to_degrees()), room[0][0], room[0][1], room[1][0], room[1][1], entry.duration - walk);
                eprintln!("MEASURE {body} from x {start_x}: worst at (leaf, jamb) x-out y z, door, grip: {at_worst:.2?}");
                eprintln!("MEASURE {body} from x {start_x}: clearance moves a joint {:.1} cm at most, {:.1} cm in one step (joint {}, phase {:.2}); pose {worst_us:.1} us at worst", most * 100.0, jump.0 * 100.0, jump.1, jump.2);
                eprintln!("MEASURE {body} from x {start_x}: a knee moves {:.1} cm at most in one step, at phase {:.2}", snap.0 * 100.0, snap.1);
                eprintln!("MEASURE {body} from x {start_x}: clearance adds {:.1} cm at most to a joint's step (joint {}, phase {:.2})", faster.0 * 100.0, faster.1, faster.2);
                if faster.0 > 0.06 {
                    through.push(format!("{body} from x {start_x}: clearance adds {:.1} cm to joint {} in one step at phase {:.2}", faster.0 * 100.0, faster.1, faster.2));
                }
                if snap.0 > 0.15 {
                    through.push(format!("{body} from x {start_x}: a knee moves {:.1} cm in one step at phase {:.2}", snap.0 * 100.0, snap.1));
                }
                for (k, part) in ["hips", "shoulders", "elbow", "hand"].into_iter().enumerate() {
                    for (o, what) in ["leaf", "jamb"].into_iter().enumerate() {
                        if room[k][o] < -2.0 {
                            through.push(format!("{body} from x {start_x}: {part} {:.1} cm into the {what} at phase {:.2}", -room[k][o], when[k][o]));
                        }
                    }
                }
                entry.finish(&mut player, &mut world);
                }
            }
        }
        for (body, _) in BODIES {
            let Some(found) = vehicle_rig::of(&lib, body) else { eprintln!("MEASURE {body}: NO RIG"); continue };
            let cabin = openings::Car::of(&found);
            for (part, _) in cabin.parts.iter().filter(|(p, _)| p.slot > 1) {
                let scale = eo_data::groundscale::vehicles() as f32;
                let Some(&(mark, crouch)) = stands(&lib, part, 0.0).first() else { eprintln!("MEASURE {body} {}: OUT OF REACH, point {:?}", part.opening.node, part.hand); continue };
                let turn = glam::Quat::from_rotation_y((-part.out.x).atan2(-part.out.z));
                let target = turn.inverse() * ((part.hand - mark) * scale) / person_scale;
                let mut pose = transfer_pose::sample(&lib, Posture::Entry(0.0)).unwrap();
                transfer_pose::crouch(&mut pose, crouch);
                let cm = transfer_pose::miss(&pose, true, target, true) * person_scale * 100.0;
                eprintln!("MEASURE {body} {}: palm to hand point {cm:.1} cm, point {:?}, stands {:?}, knees {crouch}", part.opening.node, part.hand, mark - part.hand.with_y(0.0));
            }
        }
        assert!(through.is_empty(), "{through:#?}");
    }

    /// A second F (or a move key) before the first foot is in runs the get-in back to the mark.
    #[test]
    fn a_get_in_is_given_up_until_the_first_foot_is_in() {
        boarding_test("a_get_in_is_given_up_until_the_first_foot_is_in", check_cancel);
    }

    fn check_cancel() {
        let _doors = crate::drive_switches::test_openings(false);
        assert!(!openings::on());
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let lib = eo_agents::game_people::library(&repo, new_cars()).unwrap();
        for (after, gives_up) in [(0.3, true), (0.7, false)] {
            let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
            world.load_blocking(DVec3::ZERO, 60.0);
            let mut player = Player::new(DVec3::new(2.0, 0.0, 0.05), 0.0);
            let index = player.spawn_vehicle_with_config(&mut world, VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, DVec3::ZERO, 0.0);
            for _ in 0..75 { player.fixed_step(&mut world, &StepInput::default()); }
            let mut entry = Transfer::start(&player, &world, &lib, None).unwrap();
            let Target::Car { length, station, .. } = entry.target else { panic!() };
            while entry.elapsed(&player) < walk_s(length) + after * CAR_ENTRY_SECONDS { player.fixed_step(&mut world, &hold()); }
            assert_eq!(entry.cancel(&player), gives_up, "at {after}");
            while !entry.expired(&player) { player.fixed_step(&mut world, &hold()); }
            entry.finish(&mut player, &mut world);
            if gives_up {
                assert_eq!(player.mode, Mode::OnFoot);
                assert!(player.character.feet().distance(station) < 0.3, "{}", player.character.feet());
            } else {
                assert_eq!(player.mode, Mode::Driving(index));
            }
        }
    }

    #[test]
    fn entry_from_the_passenger_side_walks_around_each_playable_car() {
        boarding_test("entry_from_the_passenger_side_walks_around_each_playable_car", check_walk_around);
    }

    fn check_walk_around() {
        let _doors = crate::drive_switches::test_openings(false);
        assert!(!openings::on());
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let lib = eo_agents::game_people::library(&repo, new_cars()).unwrap();
        assert_new(&lib, "sedan", "fleet-v5/");
        assert_new(&lib, "deliveryVan", "studio-cars/");
        for model in [VehicleModel::Sedan, VehicleModel::Hatchback, VehicleModel::DeliveryVan] {
            let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
            world.load_blocking(DVec3::ZERO, 60.0);
            let mut player = Player::new(DVec3::new(-2.0, 0.0, 0.05), 0.0);
            let index = player.spawn_vehicle_with_config(&mut world, VehicleConfig { model, ..Default::default() }, DVec3::ZERO, 0.0);
            for _ in 0..75 { player.fixed_step(&mut world, &StepInput::default()); }
            let transfer = Transfer::start(&player, &world, &lib, None).unwrap_or_else(|| panic!("{model:?} driver door is accessible"));
            let Target::Car { ref route, station, .. } = transfer.target else { panic!("expected a car") };
            assert!(route.len() >= 4 && station.x > 0.0, "{model:?} {route:?}");
            assert!(route.windows(2).all(|p| clear_walk(&world, p[0], p[1])));
            while !transfer.expired(&player) { player.fixed_step(&mut world, &hold()); }
            transfer.finish(&mut player, &mut world);
            assert_eq!(player.mode, Mode::Driving(index));
            let exit = Transfer::start(&player, &world, &lib, None).unwrap();
            while !exit.expired(&player) { player.fixed_step(&mut world, &hold()); }
            exit.finish(&mut player, &mut world);
            assert_eq!(player.mode, Mode::OnFoot);
            assert!(player.character.feet().distance(station) < 0.15);
        }
    }
}
