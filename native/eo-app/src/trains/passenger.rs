//! Bind the actual on-foot capsule to a service, independently of the filming camera.
//! Distance, door side, body transforms and all clocks come from the train feed.
use super::{GpuAgent, Line, Network, State, geo};
use crate::subway_life::PlayerBenchPose;
use eo_player::camera::on_foot;
use eo_player::tuning::FIXED_STEP_S;
use eo_player::{
    CameraView, CollisionWorld, Player, StepInput,
    rail::{CarWalk, Layout},
};
use glam::{DQuat, DVec3, Quat, Vec3};

pub(crate) mod capture;
mod central;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Ticket {
    pub route: usize,
    pub trip: i64,
    pub car: usize,
}

#[derive(Debug, Clone, Copy)]
struct Frame {
    origin: DVec3,
    rotation: DQuat,
    door: f64,
}
impl From<GpuAgent> for Frame {
    fn from(body: GpuAgent) -> Self {
        Self {
            origin: Vec3::from(body.pos).as_dvec3(),
            rotation: Quat::from_array(body.rot).as_dquat().normalize(),
            door: f64::from(body.clip_phase),
        }
    }
}
fn yaw(v: DVec3) -> f64 {
    v.x.atan2(v.z)
}
fn forward(y: f64) -> DVec3 {
    DVec3::new(y.sin(), 0., y.cos())
}

impl Frame {
    fn local(self, p: DVec3) -> DVec3 {
        self.rotation.inverse() * (p - self.origin)
    }
    fn world(self, p: DVec3) -> DVec3 {
        self.origin + self.rotation * p
    }
    fn heading(self) -> f64 {
        yaw(self.rotation * DVec3::Z)
    }
}

impl Ticket {
    fn layout(self, net: &Network) -> Layout {
        let l = &net.lines[self.route];
        Layout::for_car(l.tier(), self.car == 0 || self.car + 1 == l.cars.len())
    }
    fn frame(self, net: &Network, s: State) -> Frame {
        net.lines[self.route].car(s, self.car).into()
    }
}

/// The current support transform for the player's locomotion controllers.
/// Never continue a stride using positions from different floors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RiderFloor {
    id: Ticket,
    frame: Frame,
    walking: bool,
}
impl RiderFloor {
    pub(crate) fn same_car(self, other: Self) -> bool {
        self.id == other.id
    }
    pub(crate) fn gait_position(self, player: &Player) -> (DVec3, f64) {
        let heading = self.frame.heading();
        let mut feet = self.frame.local(player.drawn_feet());
        // The capsule advances in 60 Hz ticks. Between ticks, the gait's
        // distance limiter expects a render frame of travel. Account for
        // the substep on the floor only, never move the body or hand target.
        if self.walking && player.ground_speed > 0. {
            let remainder = player.accumulator_s().clamp(0., FIXED_STEP_S);
            feet += forward(player.facing_yaw - heading) * (player.ground_speed * remainder);
        }
        (feet, heading)
    }

    pub(crate) fn seated_rotation(self, facing_yaw: f64) -> Quat {
        let local = DQuat::from_rotation_y(facing_yaw - self.frame.heading());
        (self.frame.rotation * local).as_quat()
    }
}

#[derive(Debug)]
struct Cabin {
    id: Ticket,
    walk: CarWalk,
    occupied: Vec<DVec3>,
    frame: Frame,
    local_facing: f64,
    extension: f64,
    shoulder_side: f64,
    show_body: bool,
    grip: Option<Grip>,
    // Interpolate the step from the platform, including the boarding well.
    entry: Option<(DVec3, f64)>,
    exit: Option<Exit>,
}

#[derive(Debug)]
struct Grip {
    // Keep contact in the moving car as the fingers open. On a turn,
    // release in the rider's frame so the hand cannot cross the torso.
    pole: DVec3,
    relative: DVec3,
    progress: f64,
}

impl Cabin {
    fn update_grip(&mut self, height: f64, stopped: bool, dt: f64) {
        let facing = forward(self.local_facing);
        let rod = if stopped && self.entry.is_none() && self.exit.is_none() {
            self.walk.right_grip(facing, height)
        } else {
            None
        };
        if let Some(rod) = rod {
            let relative = DQuat::from_rotation_y(-self.local_facing) * (rod - self.walk.feet());
            let grip = self.grip.get_or_insert(Grip {
                pole: rod,
                relative,
                progress: 0.,
            });
            if relative.distance_squared(grip.relative) < 1e-6 {
                grip.progress = (grip.progress + dt / 0.40).min(1.);
                return;
            }
        }
        if let Some(grip) = &mut self.grip {
            let relative =
                DQuat::from_rotation_y(-self.local_facing) * (grip.pole - self.walk.feet());
            if relative.z > 0.12 && relative.distance(grip.relative) < 0.07 {
                grip.relative = relative;
            }
            grip.progress -= dt / 0.16;
            if grip.progress <= 0. {
                self.grip = None;
            }
        }
    }

    fn clearance_blend(distance: f64) -> f64 {
        let u = ((distance - 0.16) / 0.54).clamp(0., 1.);
        u * u * (3. - 2. * u)
    }

    // Ease a confined camera into the eye independently of the seat clock.
    // Applying this nonlinear curve to an already eased transfer caused the
    // last half metre beside the head to pass in one or two frames.
    fn shoulder_blend(&self, distance: f64) -> f64 {
        Self::clearance_blend(distance) * self.walk.seat_camera_reach()
    }

    fn constrain_camera(&mut self, room: f64, dt: f64) {
        // Retract to the swept limit. Re-extend with the existing enclosed
        // camera response and keep its dead band around body visibility.
        self.extension = if room <= self.extension {
            room
        } else {
            room - (room - self.extension) * (-on_foot::CAB_RATE * dt).exp()
        };
        let threshold = if self.show_body {
            on_foot::CAB_BODY_CULL_DISTANCE
        } else {
            on_foot::CAB_BODY_REVEAL_DISTANCE
        };
        self.show_body = self.extension * self.shoulder_blend(self.extension) > threshold;
    }

    fn follow_aisle(&mut self, height: f64, dir: DVec3, dt: f64) {
        // Ease across the rider's back when the right shoulder would
        // catch an upright. Sweep the interpolated arm as well as the
        // candidate sides so it cannot travel through the obstruction.
        // Keep the chosen side while rounding the head. Obstructions still
        // retract the offset, but cannot switch shoulders halfway through.
        if self.walk.seat_pose().is_some() {
            let room = self.shoulder_arm(height, dir, self.shoulder_side).length();
            self.constrain_camera(room, dt);
            return;
        }
        let right = self.shoulder_arm(height, dir, 1.).length();
        let mut goal = 1.;
        if right < 1.095 * height / 1.65 {
            let gain = self.shoulder_arm(height, dir, -1.).length() - right;
            let t = ((gain - 0.025) / 0.38).clamp(0., 1.);
            goal -= 1.85 * t * t * (3. - 2. * t);
        }
        let rate = if goal < self.shoulder_side { 2. } else { 1. } * on_foot::CAB_RATE;
        self.shoulder_side = goal + (self.shoulder_side - goal) * (-rate * dt).exp();
        let room = if (self.shoulder_side - 1.).abs() < 0.001 {
            self.shoulder_side = 1.;
            right
        } else {
            self.shoulder_arm(height, dir, self.shoulder_side).length()
        };
        self.constrain_camera(room, dt);
    }

    fn shoulder_arm(&self, height: f64, dir: DVec3, side: f64) -> DVec3 {
        if self.entry.is_some() || self.exit.is_some() {
            return DVec3::ZERO;
        }
        let arm = (dir.cross(DVec3::Y) * (0.23 * side) - dir * 1.095) * (height / 1.65);
        // Arc out beside the head before going first-person. Sweep that
        // same arc against occupants, uprights and the sides of the car.
        let inset = 1. - self.walk.seat_camera_reach();
        let arm = DQuat::from_rotation_y(side * std::f64::consts::FRAC_PI_2 * inset) * arm;
        let drop = self.walk.seat_pose().map_or(0., |pose| {
            pose.progress * crate::subway_life::BENCH_CAMERA_DROP_M
        });
        let origin = self.walk.feet() + self.frame.rotation.inverse() * (DVec3::Y * (1.58 - drop));
        let back = arm.normalize();
        let room = self.walk.shoulder_back(
            origin,
            self.frame.rotation.inverse() * back,
            arm.length(),
            &self.occupied,
        );
        back * room
    }
}

mod access;

#[derive(Debug)]
struct Exit {
    from: DVec3,
    to: DVec3,
    platform: Option<Platform>,
    elapsed: f64,
}

#[derive(Debug, Clone, Copy)]
struct Platform {
    route: usize,
    stop: usize,
    along: f64,
    across: f64,
    camera_back: f64,
}

impl Platform {
    // Footpaths follow the same surveyed centreline as the instanced platform
    // modules. Keep the signed coordinate on the applicable boarding side.
    fn axes(&self, l: &Line) -> (DVec3, DVec3, DVec3) {
        let p = l.point(self.along);
        let tangent = ((l.point(self.along + 0.25) - l.point(self.along - 0.25))
            * DVec3::new(1., 0., 1.))
        .normalize_or(DVec3::Z);
        (
            p,
            tangent,
            DVec3::Y.cross(tangent) * f64::from(l.boarding(self.stop)),
        )
    }
    fn new(net: &Network, id: Ticket, stop: usize, feet: DVec3) -> Self {
        let l = &net.lines[id.route];
        let mut p = Self {
            route: id.route,
            stop,
            along: l.service.calls[stop].distance,
            across: 0.,
            camera_back: 1.6,
        };
        for _ in 0..4 {
            let (pos, axis, _) = p.axes(l);
            p.along += (feet - pos).dot(axis);
        }
        let (pos, _, cross) = p.axes(l);
        p.across = (feet - pos).dot(cross);
        p
    }
    /// Place a new session by a door of the consist that will serve this stop.
    /// Use the same truck chords, car orientation and landing test as alighting.
    /// This works before the first departure and on either side of an island.
    fn start(net: &Network, route: usize, stop: usize) -> Option<(Option<Self>, DVec3, f64)> {
        let line = net.lines.get(route)?;
        let call = line.service.calls.get(stop)?;
        let state = State {
            stop,
            distance: call.distance,
            speed: 0.,
            doors: 1.,
        };
        for car in 0..line.cars.len() {
            let id = Ticket {
                route,
                trip: 0,
                car,
            };
            let frame = id.frame(net, state);
            let layout = id.layout(net);
            let side = frame.door.signum();
            // Prefer the central, double-width doors. Keep exchanges clear.
            let mut best = None;
            let mut cost = f64::INFINITY;
            for &z in layout.doors() {
                let sill = DVec3::new(layout.half_width() * side, layout.floor(), z);
                let Some(exit) = Self::landing(net, id, stop, frame, sill) else {
                    continue;
                };
                let out = frame.rotation * DVec3::X * side;
                let mut platform = exit.platform;
                let feet = if let Some(p) = platform.as_mut() {
                    // Wait behind the tactile band when space permits.
                    central::step(net, p, exit.to, out * 0.5)
                        .unwrap_or_else(|| p.walk(line, out * 0.5).0)
                } else if line.r.stops[stop].name == "Embarcadero" {
                    exit.to + out * 0.5
                } else {
                    let p = exit.to + out * 0.35;
                    p.with_y(line.ground.y(p.x, p.z))
                };
                if !layout.can_board(frame.local(feet), frame.door) {
                    continue;
                }
                let score = z.abs();
                if score < cost {
                    best = Some((platform, feet, yaw(-out)));
                    cost = score;
                }
            }
            if best.is_some() {
                return best;
            }
        }
        None
    }

    fn landing(net: &Network, id: Ticket, stop: usize, frame: Frame, feet: DVec3) -> Option<Exit> {
        let line = &net.lines[id.route];
        let mid = line.service.calls[stop].distance;
        let high = line.path.underground(mid)
            || line.tier() != 1
            || line.r.line == "T"
            || line.span(stop) >= 40.;
        let from = frame.world(feet);
        let (platform, to) = if high {
            let mut p = Self::new(net, id, stop, from);
            // Never clamp the passenger from an overhanging door to a
            // distant platform end. They must walk to an aligned doorway.
            if (p.along - mid).abs() > line.span(stop) - 0.30 {
                return None;
            }
            let mut target = p.walk(line, DVec3::ZERO).0;
            if let Some(island) = p.island(net, target, DVec3::ZERO) {
                target = island;
            }
            (
                (line.r.stops[stop].name != "Embarcadero").then_some(p),
                target,
            )
        } else {
            let mut at = from + frame.rotation * DVec3::X * frame.door.signum() * 0.45;
            at.y = line.ground.y(at.x, at.z);
            (None, at)
        };
        ((to - from).with_y(0.).length() <= 1.05 && (to.y - from.y).abs() <= 1.1).then_some(Exit {
            from,
            to,
            platform,
            elapsed: 0.,
        })
    }
    fn island(&mut self, net: &Network, feet: DVec3, delta: DVec3) -> Option<DVec3> {
        central::step(net, self, feet, delta)
            .or_else(|| super::mission_walk::step(net, self.route, self.stop, feet, delta))
    }
    fn walk(&mut self, l: &Line, delta: DVec3) -> (DVec3, bool) {
        let (_, along, cross) = self.axes(l);
        let mid = l.service.calls[self.stop].distance;
        let half = (l.span(self.stop) - 0.45).max(1.);
        let [edge, height, width] = geo::platform(l.tier() == 0, l.tier() == 2);
        let width = l.platform_fits[self.stop].position(edge + width) - edge;
        let lo = f64::from(edge) + 0.30;
        // Keep the player clear of kiosks, columns, stairwells and station walls.
        let high = (f64::from(edge + width) - 1.42).max(lo + 0.18);
        self.along = (self.along + delta.dot(along)).clamp(mid - half, mid + half);
        let desired = self.across + delta.dot(cross);
        self.across = desired.clamp(lo, high);
        let (point, _, side) = self.axes(l);
        let feet = point + side * self.across + DVec3::Y * f64::from(height);
        // The rear guard on every raised surface bay is continuous.
        // Only the open ends can hand control back to street physics.
        let street = l.tier() == 1 && l.r.line != "T" && l.span(self.stop) < 40.;
        let exit = street
            && !l.path.underground(mid)
            && desired > high
            && (l.ground.y(feet.x, feet.z) - feet.y).abs() < 1.1;
        (feet, exit)
    }
}

impl Network {
    fn boardable(&self, time: f64, p: DVec3) -> Option<(Ticket, Frame)> {
        let mut best = None;
        let mut distance = f64::INFINITY;
        for (route, l) in self.lines.iter().enumerate() {
            if !self.candidate(route, p) {
                continue;
            }
            for (trip, s) in self.boarding_trips(route, time) {
                if s.doors < 0.95 || s.speed != 0. {
                    continue;
                }
                let [x, z] = l.path.xz_at(s.distance);
                if (x - p.x).abs() > 115. || (z - p.z).abs() > 115. {
                    continue;
                }
                for car in 0..l.cars.len() {
                    let id = Ticket { route, trip, car };
                    let f = id.frame(self, s);
                    let v = f.local(p);
                    let layout = id.layout(self);
                    let dz = layout
                        .doors()
                        .iter()
                        .map(|z| (v.z - z).abs())
                        .fold(f64::INFINITY, f64::min);
                    if dz > 1.0 || v.x.abs() > layout.half_width() + 1.2 {
                        continue;
                    }
                    if !layout.can_board(v, f.door) {
                        continue;
                    }
                    let sill = v
                        .with_x(layout.half_width() * f.door.signum())
                        .with_y(layout.floor());
                    let Some(exit) = Platform::landing(self, id, s.stop, f, sill) else {
                        continue;
                    };
                    // The same Muni car serves both street-level and raised
                    // platforms. A high platform cannot be boarded from below.
                    if (exit.to.y - p.y).abs() > 0.26 {
                        continue;
                    }
                    if let Some(roster) = &self.riders
                        && !roster.door_clear(l, id, s, time, v)
                    {
                        continue;
                    }
                    // A full step must fit before door closure. Don't step into
                    // a car on a different level, or through a moving door.
                    if !l
                        .service
                        .trip(time + 0.75, trip)
                        .is_some_and(|later| later.stop == s.stop && later.doors >= 0.9)
                    {
                        continue;
                    }
                    let d = dz.hypot(v.x.abs() - layout.half_width());
                    if d < distance {
                        distance = d;
                        best = Some((id, f))
                    }
                }
            }
        }
        best
    }
    fn candidate(&self, route: usize, feet: DVec3) -> bool {
        let cell = super::cell(feet.x, feet.z);
        self.route_cells
            .get(&cell)
            .is_some_and(|bits| *bits & (1u64 << route) != 0)
    }
    fn initial(&self, line: &str, time: f64) -> Option<(Ticket, Frame)> {
        let (route, l) = self
            .lines
            .iter()
            .enumerate()
            .find(|(_, l)| l.r.line == line && l.r.direction == 0)?;
        let (trip, s) = l
            .service
            .trips(time)
            .min_by_key(|(trip, _)| (trip.is_negative(), trip.unsigned_abs()))?;
        let id = Ticket {
            route,
            trip,
            car: 0,
        };
        Some((id, id.frame(self, s)))
    }
}

#[derive(Default)]
pub(crate) struct Journey {
    requested: Option<&'static str>,
    station_start: Option<(usize, usize)>,
    sampled: f64,
    cabin: Option<Cabin>,
    platform: Option<Platform>,
    pressed: bool,
    enabled: bool,
    shoulder: bool,
    grip: bool,
    actor_height: f64,
    pub hint: &'static str,
}

impl Journey {
    pub fn new(requested: Option<&'static str>, enabled: bool) -> Self {
        Self {
            requested,
            enabled,
            shoulder: super::interior_option("rail-shoulder"),
            grip: super::interior_option("rail-grip"),
            actor_height: 1.75,
            ..Default::default()
        }
    }

    #[cfg(test)]
    pub fn set_shoulder(&mut self, enabled: bool, height_m: f64) {
        self.shoulder = enabled;
        self.set_actor_height(height_m);
    }

    pub fn needs_actor_height(&self) -> bool {
        self.enabled && (self.active() || self.requested.is_some())
    }

    pub fn set_actor_height(&mut self, height_m: f64) {
        if height_m.is_finite() {
            self.actor_height = height_m.clamp(1.5, 1.95);
        }
    }

    #[cfg(test)]
    pub fn set_grip(&mut self, enabled: bool) {
        self.grip = enabled;
        if !enabled && let Some(c) = &mut self.cabin {
            c.grip = None;
        }
    }

    /// Current world-space pole contact and the eased reach weight.
    pub fn rail_grip(&self) -> Option<(Vec3, f32)> {
        let c = self.cabin.as_ref()?;
        let grip = c.grip.as_ref()?;
        let target = c.walk.feet() + DQuat::from_rotation_y(c.local_facing) * grip.relative;
        let t = grip.progress;
        Some((
            c.frame.world(target).as_vec3(),
            (t * t * (3. - 2. * t)) as f32,
        ))
    }

    pub fn with_platform(mut self, start: Option<(usize, usize)>) -> Self {
        self.station_start = start;
        self
    }
    pub fn start_platform(
        &mut self,
        net: &Network,
        route: usize,
        stop: usize,
        player: &mut Player,
    ) -> bool {
        if !self.enabled || self.active() || self.requested.is_some() {
            return false;
        }
        let Some((platform, feet, facing)) = Platform::start(net, route, stop) else {
            return false;
        };
        self.station_start = None;
        self.platform = platform;
        player.yaw = facing;
        player.pitch = 0.;
        player.supported_feet(feet, 0., facing);
        true
    }
    pub fn sample_time(&self) -> Option<f64> {
        self.active().then_some(self.sampled)
    }
    pub fn detach(&mut self) {
        *self = Self {
            enabled: self.enabled,
            shoulder: self.shoulder,
            grip: self.grip,
            actor_height: self.actor_height,
            ..Self::default()
        };
    }
    pub fn active(&self) -> bool {
        self.cabin.is_some() || self.platform.is_some()
    }
    pub fn cabin(&self) -> bool {
        self.cabin.is_some()
    }
    pub(crate) fn rider_floor(&self) -> Option<RiderFloor> {
        self.cabin.as_ref().map(|c| RiderFloor {
            id: c.id,
            frame: c.frame,
            walking: c.entry.is_none()
                && c.exit.is_none()
                && c.walk.seat_pose().is_none()
                && !c.walk.on_stairs(),
        })
    }
    pub(super) fn ticket(&self) -> Option<Ticket> {
        self.cabin.as_ref().map(|c| c.id)
    }
    pub(super) fn platform_stop(&self) -> Option<(usize, usize)> {
        self.platform.map(|p| (p.route, p.stop))
    }
    fn attach(&mut self, net: &Network, id: Ticket, frame: Frame, feet: Option<DVec3>) {
        let layout = id.layout(net);
        let entry = feet.map(|feet| (frame.local(feet), 0.));
        let walk = if let Some((v, _)) = entry {
            layout.board(frame.door, v.z)
        } else if self.shoulder
            && self.grip
            && matches!(layout, Layout::BartCab | Layout::BartCoach)
        {
            // The same standing mark reached through the centre door. The
            // 22 mm stainless upright is forward and on the rider's right.
            CarWalk::new(layout, DVec3::new(0.111, layout.floor(), 0.666))
        } else {
            CarWalk::new(layout, DVec3::new(0., layout.floor(), 0.))
        };
        self.platform = None;
        self.cabin = Some(Cabin {
            id,
            walk,
            occupied: Vec::new(),
            extension: if entry.is_some() { 0. } else { f64::INFINITY },
            shoulder_side: 1.,
            show_body: entry.is_none(),
            grip: None,
            frame,
            local_facing: if entry.is_some() {
                yaw(-DVec3::X * frame.door.signum())
            } else {
                0.
            },
            entry,
            exit: None,
        });
        self.pressed = false;
    }
    pub fn seat_pose(&self) -> PlayerBenchPose {
        let Some(c) = &self.cabin else {
            return PlayerBenchPose::None;
        };
        if c.walk.is_seated() {
            return PlayerBenchPose::Seated;
        }
        match c.walk.seat_pose() {
            // The shuffle into and out of the row is still walking. Pinning
            // the first or last bench key here would slide both feet.
            Some(p) if p.progress <= 0. => PlayerBenchPose::None,
            Some(p) if p.rising => PlayerBenchPose::StandingUp {
                progress: (1. - p.progress) as f32,
            },
            Some(p) => PlayerBenchPose::SittingDown {
                progress: p.progress as f32,
            },
            None => PlayerBenchPose::None,
        }
    }

    pub fn advance(
        &mut self,
        net: &mut Network,
        time: f64,
        player: &mut Player,
        world: &mut CollisionWorld,
        input: &StepInput,
        dt: f64,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some((route, stop)) = self.station_start.take() {
            if !self.start_platform(net, route, stop, player) {
                self.hint = "No boarding surface at this stop";
                return false;
            }
        }
        let feet = player.character.feet();
        self.hint = "";
        if let Some(line) = self.requested {
            if let Some((id, f)) = net.initial(line, time) {
                self.requested = None;
                self.attach(net, id, f, None);
                player.yaw = f.heading();
                player.pitch = 0.;
            } else {
                self.hint = "Waiting for scheduled departure";
                return false;
            }
        } else if self.cabin.is_none() {
            if let Some((id, f)) = net.boardable(time, feet) {
                self.hint = "E  Board train";
                let inward = f.rotation * DVec3::NEG_X * f.door.signum();
                if input.interact
                    || (input.move_y > 0.4
                        && inward.dot(forward(player.yaw)) > 0.75
                        && f.local(feet).x.abs() < id.layout(net).half_width() + 0.5)
                {
                    self.attach(net, id, f, Some(feet));
                }
            } else if !self.active() {
                return false;
            }
        } else {
            self.pressed |= input.interact;
        }
        if !self.active() {
            return false;
        }
        // Let normal walking own the outgoing tick, including a buffered
        // jump on a high-refresh display. Never spend its accumulator twice.
        let lip = self.platform.and_then(|p| access::Lip::find(net, p, feet));
        if let Some(edge) = &lip {
            match edge.exit(net, world, player, input, dt) {
                access::Exit::Leave => {
                    self.platform = None;
                    return false;
                }
                access::Exit::Jump => self.hint = "Jump forward to leave the platform",
                access::Exit::Hold => {}
            }
        }
        self.sampled = time;
        let steps = player.supported_steps(world, dt);
        let dt = FIXED_STEP_S * steps as f64;
        if let Some(c) = self.cabin.as_mut() {
            let line = &net.lines[c.id.route];
            net.retained = Some(c.id);
            let state = line.sample_or_terminus(time, c.id.trip);
            let mut frame = c.id.frame(net, state);
            // Carry body and look direction through curves, keeping free look.
            let turn = frame.heading() - c.frame.heading();
            player.yaw += turn.sin().atan2(turn.cos());
            c.frame = frame;
            let look = player.yaw - frame.heading();
            let direction = forward(look);
            let mut velocity = (direction * input.move_y
                - DVec3::Y.cross(direction) * input.move_x)
                .clamp_length_max(1.)
                * if input.sprint { 2.45 } else { 1.48 };
            c.walk.look(direction);
            if let Some(roster) = &net.riders {
                roster.occupied(line, c.id, state, time, &mut c.occupied);
            }
            let was_seated = c.walk.seat_pose();
            let mut prev = c.walk.feet();
            let mut opening = frame.door;
            if opening.abs() >= 0.999 {
                let sill = prev.with_x(opening.signum() * c.id.layout(net).half_width());
                if line
                    .service
                    .trip(time + 0.5, c.id.trip)
                    .is_some_and(|s| s.stop != state.stop || s.doors < 0.95)
                    || (prev.x * opening > 0.6
                        && Platform::landing(net, c.id, state.stop, frame, sill).is_none())
                {
                    opening = 0.;
                }
            }
            for _ in 0..steps {
                if let Some(step) = &mut c.exit {
                    step.elapsed += FIXED_STEP_S;
                    continue;
                }
                if let Some((_, u)) = &mut c.entry {
                    *u += FIXED_STEP_S / 0.62;
                    if *u >= 1. {
                        c.entry = None;
                    }
                    continue;
                }
                let before = c.walk.feet();
                if c.walk.step(
                    FIXED_STEP_S,
                    velocity,
                    opening,
                    std::mem::take(&mut self.pressed),
                    &c.occupied,
                ) {
                    c.exit = Platform::landing(net, c.id, state.stop, frame, c.walk.feet());
                    if c.exit.is_none() {
                        opening = 0.;
                    }
                    continue;
                }
                if let Some(exit) = c.walk.gangway()
                    && velocity.z * exit > 0.
                {
                    let orientation = |i: usize| if i + 1 == line.cars.len() { -1. } else { 1. };
                    let sign = exit * orientation(c.id.car);
                    let next = if sign > 0. {
                        c.id.car.checked_sub(1)
                    } else {
                        Some(c.id.car + 1)
                    };
                    if let Some(car) = next.filter(|i| *i < line.cars.len()) {
                        let id = Ticket { car, ..c.id };
                        if let Some(walk) =
                            c.walk.cross_to(id.layout(net), -sign * orientation(car))
                        {
                            // Keep the stride, not the distance between car
                            // origins. The last cab faces the other way.
                            let turn = orientation(c.id.car) * orientation(car);
                            let stride = (c.walk.feet() - prev) * turn;
                            let used = (c.walk.feet().z - before.z) / velocity.z;
                            let remaining = (FIXED_STEP_S - used).clamp(0., FIXED_STEP_S);
                            velocity *= turn;
                            let next = id.frame(net, state);
                            prev = walk.feet() - stride;
                            c.walk = walk;
                            c.frame = next;
                            c.id = id;
                            if let Some(roster) = &net.riders {
                                roster.occupied(line, c.id, state, time, &mut c.occupied);
                            }
                            net.retained = Some(id);
                            c.local_facing = player.yaw - next.heading();
                            frame = next;
                            opening = next.door;
                            // CarWalk stops as soon as its sweep crosses the
                            // coupling. Complete that tick on the new deck.
                            if remaining > 0. {
                                c.walk.step(remaining, velocity, 0., false, &c.occupied);
                            }
                            continue;
                        }
                    }
                    break;
                }
            }
            let mut local = c.walk.feet();
            let mut speed = if dt > 0. {
                (local - prev).length() / dt
            } else {
                // A display frame between fixed ticks is not a stop. Preserve
                // both stride and facing while the train advances underfoot.
                player.ground_speed
            };
            if let Some((from, t)) = c.entry {
                local = from.lerp(local, t * t * (3. - 2. * t));
                speed = 1.2;
                self.hint = "Boarding";
            } else if let Some(p) = c.walk.seat_pose() {
                let old = was_seated.map_or(look, |old| yaw(old.facing));
                let angle = yaw(p.facing) - old;
                player.yaw += angle.sin().atan2(angle.cos());
                c.local_facing = yaw(p.facing);
                if p.progress > 0. {
                    speed = 0.
                }
                self.hint = "E  Stand up";
            } else {
                if dt > 0. && speed > 0.01 {
                    c.local_facing = yaw(local - prev)
                }
                self.hint = if c.walk.can_sit(&c.occupied) {
                    "E  Sit in free seat"
                } else if opening.abs() >= 0.999 {
                    "Walk through the open doorway to exit"
                } else {
                    "Walk along aisle and face a free seat"
                };
            }
            if self.grip {
                c.update_grip(
                    self.actor_height,
                    speed < 0.01 && velocity == DVec3::ZERO,
                    dt,
                );
            }
            if self.shoulder {
                c.follow_aisle(self.actor_height, forward(player.yaw), dt);
            }
            let mut pos = frame.world(local);
            // Keep the last supported heading across the final step off.
            // The user can release the key while crossing the gap.
            let facing = frame.heading() + c.local_facing;
            if let Some(exit) = &c.exit {
                let t = (exit.elapsed / 0.41).min(1.);
                pos = exit.from.lerp(exit.to, t * t * (3. - 2. * t));
                speed = (exit.to - exit.from).length() / 0.41;
                self.hint = "Stepping off";
                if t >= 1. {
                    self.platform = exit.platform;
                    if line.service.trip(time, c.id.trip).is_some() {
                        net.retained = None;
                    }
                    self.cabin = None;
                    self.hint = "On platform";
                }
            }
            player.supported_feet(pos, speed, facing);
            return true;
        }
        if let Some(p) = self.platform.as_mut() {
            let l = &net.lines[p.route];
            let dir = forward(player.yaw);
            let velocity = (dir * input.move_y - DVec3::Y.cross(dir) * input.move_x)
                .clamp_length_max(1.)
                * if input.sprint { 3.1 } else { 1.58 };
            let (at, exit) = p
                .island(net, feet, velocity * dt)
                .map(|at| (at, false))
                .unwrap_or_else(|| p.walk(l, velocity * dt));
            let at = lip.map_or(at, |edge| edge.walk(p, velocity * dt, at));
            let speed = if dt > 0. {
                (at - feet).length() / dt
            } else {
                player.ground_speed
            };
            player.supported_feet(
                at,
                speed,
                if dt > 0. && speed > 0.02 {
                    yaw(velocity)
                } else {
                    player.facing_yaw
                },
            );
            if exit {
                self.platform = None;
            }
            if self.hint.is_empty() {
                self.hint = "Platform  ·  E at an open door to board"
            }
            return true;
        }
        false
    }
    pub fn lens(&self, player: &Player, first_person: bool, view: &mut CameraView) {
        if !self.active() {
            return;
        }
        let dir = forward(player.yaw);
        let forward = dir * player.pitch.cos() - DVec3::Y * player.pitch.sin();
        let drop = self
            .cabin
            .as_ref()
            .and_then(|c| c.walk.seat_pose())
            .map_or(0., |p| p.progress * crate::subway_life::BENCH_CAMERA_DROP_M);
        let eye = player.character.feet() + DVec3::Y * (1.58 - drop);
        // Match the measured passenger study and discard any roll from the
        // preceding walking/swimming camera when changing support.
        view.fov_deg = 56.;
        view.roll = 0.;
        view.eye = eye;
        view.forward = forward;
        view.body_visible = false;
        if first_person {
            return;
        }
        if let Some(c) = &self.cabin {
            if self.shoulder {
                let arm = c
                    .shoulder_arm(self.actor_height, dir, c.shoulder_side)
                    .clamp_length_max(c.extension);
                // Fade the composition into the standing eye point below
                // head clearance. Keep free look independent of the torso.
                let w = c.shoulder_blend(arm.length());
                let reach = arm * w;
                let height = (self.actor_height * (1.44 / 1.65)).min(1.63);
                let pitch = (player.pitch + 0.116 * w).clamp(-1.54, 1.54);
                view.eye = eye + reach + DVec3::Y * ((height - 1.58) * w);
                view.forward = dir * pitch.cos() - DVec3::Y * pitch.sin();
                view.fov_deg = 56. - 4. * w;
                view.body_visible = c.show_body && reach.length() > on_foot::CAB_BODY_CULL_DISTANCE;
                return;
            }
            if c.walk.on_stairs() || c.walk.seat_pose().is_some() {
                return;
            }
        }
        if let Some(p) = self.platform
            && p.camera_back < 1.6
        {
            let w = Cabin::clearance_blend(p.camera_back);
            let reach = p.camera_back * w;
            view.eye = eye - dir * reach + DVec3::Y * (0.075 * w);
            view.forward = (forward * 2. + dir * reach - DVec3::Y * (0.21 * w)).normalize_or(dir);
            view.body_visible = reach > 0.56;
            return;
        }
        // Keep the trailing lens between the occupant and the nearest shell.
        let mut back = if self.cabin.is_some() { 1.14 } else { 1.6 };
        if let Some(c) = &self.cabin {
            let p = c.frame.local(eye);
            let d = c.frame.rotation.inverse() * (-dir);
            back = c.walk.camera_back(p, d, back);
        }
        if back > 0.56 {
            view.eye = eye - dir * back + DVec3::Y * 0.075;
            view.forward = (forward * 2.0 + dir * back - DVec3::Y * 0.21).normalize_or(dir);
            view.body_visible = true;
        }
    }
}

#[cfg(test)]
pub(in crate::trains) mod tests {
    use super::super::{Datum, Ground, Library, rail, routes};
    use super::*;
    use eo_player::{BuildingSet, GroundProvider, SurfaceMesh, TileKey};
    use std::sync::Arc;

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.
        }
        fn surface_tile(&self, _: TileKey) -> Option<SurfaceMesh> {
            None
        }
    }
    mod central_walk;
    mod frames;

    // Recover the actual rendered joints from the same 3x4 skinning rows
    // uploaded by the gameplay capture. The agent has its own scale and yaw.
    fn probe_rail_grip(
        lib: &Library,
        agent: &GpuAgent,
        rows: &[[f32; 4]],
        target: Option<(Vec3, f32)>,
    ) {
        use eo_agents::pose_pool::{J_R_FARM, J_R_FINGER0, J_R_FINGER2, J_R_HAND, J_R_UARM};
        let Some((world, weight)) = target else {
            return;
        };
        if weight < 0.999 {
            return;
        }
        let bind = lib
            .player_live_rig
            .as_ref()
            .map(|r| &r.bind)
            .or_else(|| lib.hero_locomotion.as_ref().map(|r| &r.bind))
            .expect("a standing grip requires a live palette");
        let joint = |i: usize| {
            let point = Vec3::from_array(bind[i]).extend(1.);
            let row = |k: usize| glam::Vec4::from_array(rows[3 * i + k]).dot(point);
            Vec3::new(row(0), row(1), row(2)) * agent.scale
        };
        let pole = Quat::from_array(agent.rot).inverse() * (world - Vec3::from_array(agent.pos));
        let upper = joint(J_R_FARM) - joint(J_R_UARM);
        let forearm = joint(J_R_HAND) - joint(J_R_FARM);
        let palm = joint(J_R_FINGER2) - joint(J_R_HAND);
        let bend = (-upper).angle_between(forearm).to_degrees();
        let rise = forearm.normalize().y.asin().to_degrees();
        let wrist = forearm.angle_between(palm).to_degrees();
        let contact = (joint(J_R_FINGER2) - pole).with_y(0.).length() * 1000.;
        let [base, mid, tip] = [0, 1, 2].map(|j| (joint(J_R_FINGER0 + j) - pole) * 1000.);
        let nearest = |a: Vec3, b: Vec3| {
            let d = (b - a).with_y(0.);
            let t = (-a.dot(d) / d.length_squared().max(1e-6)).clamp(0., 1.);
            (a.with_y(0.) + d * t).length()
        };
        let thumb = nearest(base, mid).min(nearest(mid, tip));
        let bend_thumb = (mid - base).angle_between(tip - mid).to_degrees();
        eprintln!(
            "rail thumb: nearest axis {thumb:.1} mm, distal radius {:.1} mm, bend {bend_thumb:.1}°, offsets {base:.1?} {mid:.1?} {tip:.1?} mm",
            tip.with_y(0.).length(),
        );
        eprintln!(
            "rail grip: elbow {bend:.1}°, forearm rise {rise:.1}°, wrist {wrist:.1}°, knuckle radius {contact:.1} mm"
        );
        assert!(bend.is_finite() && rise > 0. && wrist.is_finite());
        assert!(
            (20.0..55.0).contains(&contact),
            "hand missed the pole: {contact:.1} mm"
        );
    }

    // CPU evaluation of the same LOD0 bind vertices and palette rows as
    // ag_pose, including skin weights. Joint centres miss sleeve/skin overlap.
    fn hand_clearance(
        lib: &Library,
        agent: &GpuAgent,
        rows: &[[f32; 4]],
        pole: Vec3,
    ) -> (f32, f32) {
        use eo_agents::pose_pool::{J_L_FARM, J_L_FINGER4, J_R_FARM, J_R_FINGER0, J_R_FINGER4};
        let m = &lib.models[agent.model as usize];
        let mesh = &lib.meshes[m.meshes[0] as usize];
        // Ordinary walking switches back to the GPU's baked clip blend.
        let mut baked = Vec::new();
        let rows = if rows.is_empty() {
            assert_eq!(mesh.pad[2], 0, "live mesh has no palette");
            for j in 0..mesh.pad[1] as usize {
                let blend = eo_agents::rig::joint_rows(lib, agent, j).expect("missing baked joint");
                baked.extend(blend.map(|row| row.to_array()));
            }
            baked.as_slice()
        } else {
            rows
        };
        let axis = Quat::from_array(agent.rot).inverse() * (pole - Vec3::from_array(agent.pos));
        let mut hand = f32::INFINITY;
        let mut nearest = (0, Vec3::ZERO);
        let mut thumb = f32::INFINITY;
        for &idx in
            &lib.indices[mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize]
        {
            let v = &lib.vertices[mesh.base_vertex as usize + idx as usize];
            let bone = v.joints[(0..4).max_by_key(|&k| v.weights[k]).unwrap()] as usize;
            if !(J_L_FARM..=J_L_FINGER4 + 2).contains(&bone)
                && !(J_R_FARM..=J_R_FINGER4 + 2).contains(&bone)
            {
                continue;
            }
            let p = Vec3::from(v.pos).extend(1.);
            let mut skin = Vec3::ZERO;
            for (&j, &w) in v.joints.iter().zip(&v.weights) {
                if w == 0 {
                    continue;
                }
                let dot = |k: usize| glam::Vec4::from_array(rows[j as usize * 3 + k]).dot(p);
                skin += Vec3::new(dot(0), dot(1), dot(2)) * (f32::from(w) / 255.);
            }
            let radius = (skin * agent.scale - axis).with_y(0.).length() * 1000.;
            if radius < hand {
                nearest = (bone, (skin * agent.scale - axis) * 1000.);
            }
            hand = hand.min(radius);
            if (J_R_FINGER0..=J_R_FINGER0 + 2).contains(&bone) {
                thumb = thumb.min(radius);
            }
        }
        if hand < 22. {
            eprintln!("rail closest bone {} at {:.2?} mm", nearest.0, nearest.1);
        }
        (hand, thumb)
    }

    fn probe_rail_walk(a: &mut Walk, lib: &Library) {
        let axis = DVec3::new(-0.25, 0.9906, 1.);
        let mut walkers = [0., 0.25, 0.5, 0.75].map(|stride| {
            let mut visual = crate::agents::PlayerVisual::default();
            visual.time = a.time - 0.5;
            (stride, visual)
        });
        let mut body = vec![];
        let mut minimum = [f32::INFINITY; 3];
        for step in 0..=40 {
            if step > 0 {
                a.run(1, DVec3::Z, false);
            }
            let c = a.passenger.cabin.as_ref().unwrap();
            let pole = c.frame.world(axis).as_vec3();
            for (stride, visual) in &mut walkers {
                if step == 1 {
                    visual.phase = *stride;
                    visual.loco.phase = *stride;
                }
                visual.set_rail_passenger(&a.passenger);
                for _ in 0..if step == 0 { 30 } else { 1 } {
                    body.clear();
                    visual.instances(lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
                }
                let agent = body
                    .iter()
                    .find(|a| a.flags & eo_agents::AGENT_PLAYER != 0)
                    .unwrap();
                let (hand, thumb) = hand_clearance(lib, agent, &visual.hero_rows, pole);
                let phase = if step == 0 {
                    0
                } else if visual.rail_grip.is_some() {
                    1
                } else {
                    2
                };
                minimum[phase] = minimum[phase].min(hand);
                if (step < 12 && *stride == 0.) || hand < 22. {
                    eprintln!(
                        "rail clearance step {step}, stride {stride}: hand {hand:.2} mm, thumb {thumb:.2} mm"
                    );
                }
                if step == 0 && *stride == 0. {
                    eprintln!("rail thumb: closest skin {thumb:.1} mm from axis at hold");
                    assert!(thumb.is_finite());
                }
            }
        }
        eprintln!(
            "rail hands: nearest skin from 22 mm shaft axis at hold, release, walk = {minimum:.1?} mm"
        );
        assert!(
            minimum.iter().all(|d| d.is_finite() && *d >= 22.0),
            "skin entered the 22 mm post: {minimum:.2?}"
        );
        assert!(a.passenger.rail_grip().is_none());
        assert!(a.passenger.cabin.as_ref().unwrap().walk.feet().z > 1.6);
        a.run(2, DVec3::ZERO, false);
    }

    fn probe_seated_passenger(a: &mut Walk, lib: &Library) {
        use eo_agents::motion::Family;
        a.run(24, DVec3::Z, false);
        a.player.yaw = a.passenger.cabin.as_ref().unwrap().frame.heading() + yaw(DVec3::X);
        a.run(165, DVec3::ZERO, true);
        assert!(matches!(a.passenger.seat_pose(), PlayerBenchPose::Seated));
        let c = a.passenger.cabin.as_ref().unwrap();
        let seat = c.walk.feet();
        let facing = c.walk.seat_pose().unwrap().facing;
        let start = c.frame;
        let mut visual = crate::agents::PlayerVisual::default();
        let mut body = Vec::new();
        let mut view = CameraView {
            eye: DVec3::ZERO,
            forward: DVec3::Z,
            fov_deg: 0.,
            roll: 0.,
            body_visible: true,
        };
        // Look a little away from the torso. The head must turn with the car
        // while the body stays aligned to the same bolted seat.
        a.player.yaw += 0.21;
        let mut turn: f64 = 0.;
        let boarding = a.time;
        let mission = a.net.lines[c.id.route]
            .service
            .call_times(c.id.trip, 4)
            .unwrap()
            .0;
        for sample in 0..=96 {
            let time = boarding + (mission - boarding) * f64::from(sample) / 96.;
            a.time = time;
            a.run(1, DVec3::ZERO, false);
            let c = a.passenger.cabin.as_ref().unwrap();
            let heading = c.frame.heading();
            turn = turn.max(forward(heading).distance(forward(start.heading())));
            let feet = c.frame.world(seat);
            assert!(a.player.drawn_feet().distance(feet) < 1e-5);
            assert_eq!(a.player.ground_speed, 0.);
            assert!(a.passenger.rail_grip().is_none());
            a.passenger.lens(&a.player, false, &mut view);
            assert!(!view.body_visible && view.eye.distance(feet + DVec3::Y * 1.14) < 1e-5);
            assert!(view.forward.dot(forward(heading + yaw(facing) + 0.21)) > 0.99999);

            // The seated lens normally hides the local body. Exercise the
            // same pose feed with visibility forced on to check the clip.
            visual.set_rail_passenger(&a.passenger);
            visual.set_bench_sit(a.passenger.seat_pose(), 0.);
            visual.time = time - FIXED_STEP_S;
            body.clear();
            visual.instances(lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
            let rider = body[0];
            assert_eq!((rider.speed, rider.steer), (0., 0.));
            assert!(Vec3::from_array(rider.pos).as_dvec3().distance(feet) < 0.002);
            let q = Quat::from_array(rider.rot).as_dquat();
            assert!((q * DVec3::Z).dot(c.frame.rotation * facing) > 0.99999);
            assert!((q * DVec3::Y).dot(c.frame.rotation * DVec3::Y) > 0.99999);
            if let Some((slot, phase)) =
                lib.meta
                    .motion
                    .sample_loop(Family::SitBench, "player-self", visual.time, 0.)
            {
                assert_eq!((rider.clip, rider.clip_phase), (slot, phase));
            }
        }
        eprintln!(
            "rail seating: maximum sampled turn {:.1} degrees, bench clip {:?}",
            (2. * (0.5 * turn).min(1.).asin()).to_degrees(),
            lib.meta.motion.pick_loop(Family::SitBench, "player-self")
        );
        assert!(turn > 0.03, "route samples must include a curve");
    }

    fn walking_library() -> Library {
        use eo_agents::motion;
        // One known stride. This regression runs even without the optional
        // animation files, through the same player pose feed as gameplay.
        let mut lib = Library::default();
        lib.meta.people_models.push(lib.meta.player_model);
        let m = &mut lib.meta.motion;
        m.walk_frames = motion::WALK_FRAMES;
        m.styles.push(motion::StyleMeta {
            name: "Neutral".into(),
            stride: 1.4,
            speed: 1.48,
            ..Default::default()
        });
        m.group_walk = vec![vec![[1.4, 1.48]]];
        m.realistic_gait = true;
        lib
    }

    #[test]
    fn train_animated_stride_tracks_fixed_steps_at_high_refresh() {
        let lib = walking_library();
        let mut a = Walk::new();
        let (id, frame) = a.net.initial("BART", a.time).unwrap();
        let stride = 1.4 * lib.meta.person_scale(0);
        a.passenger.set_grip(false);
        for hz in [30, 60, 120, 144, 240] {
            a.time = 4.;
            a.player = Player::new(DVec3::ZERO, 0.);
            a.passenger.attach(&a.net, id, frame, None);
            a.run(1, DVec3::Z, false);
            let start = a.passenger.cabin.as_ref().unwrap().walk.feet();
            let mut visual = crate::agents::PlayerVisual::default();
            let mut body = Vec::new();
            visual.set_rail_passenger(&a.passenger);
            visual.instances(&lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
            let mut travelled = 0.;
            let dt = 1. / f64::from(hz);
            let input = StepInput {
                move_y: 1.,
                ..Default::default()
            };
            for _ in 0..hz {
                assert!(a.passenger.advance(
                    &mut a.net,
                    a.time,
                    &mut a.player,
                    &mut a.world,
                    &input,
                    dt
                ));
                a.time += dt;
                let prior = visual.phase;
                body.clear();
                visual.set_rail_passenger(&a.passenger);
                visual.instances(&lib, &a.player, &a.world, true, dt, &mut body);
                assert_eq!(body[0].pos, a.player.drawn_feet().as_vec3().to_array());
                assert_eq!(body[0].model, lib.meta.player_model);
                assert_eq!(
                    body[0].flags,
                    eo_agents::AGENT_PLAYER | eo_agents::AGENT_RAIL_RIDER
                );
                travelled += (visual.phase - prior).rem_euclid(1.) * stride;
            }
            let floor = a
                .passenger
                .cabin
                .as_ref()
                .unwrap()
                .walk
                .feet()
                .distance(start);
            eprintln!("rail gait {hz} Hz: walk {floor:.4} m, stride {travelled:.4} m");
            assert!((floor - 1.48).abs() < 1e-4);
            assert!((floor - travelled).abs() < 1e-4, "{hz} Hz");
        }
    }

    #[test]
    fn train_animated_walk_follows_the_car_floor_on_curves() {
        use crate::agents::PlayerVisual;
        use eo_agents::{AGENT_PLAYER, AGENT_RAIL_RIDER};
        let lib = walking_library();
        let mut a = Walk::new();
        let (id, frame) = a.net.initial("BART", a.time).unwrap();
        a.passenger.attach(&a.net, id, frame, None);
        let mut rider = PlayerVisual::default();
        let mut reference = PlayerVisual::default();
        let mut body = Vec::new();
        let mut local = DVec3::new(0.12, 0.9906, 0.25);
        let mut saw_blend = false;
        let mut saw_turn_step = false;
        for tick in 0..140 {
            // Compare the same footwork in a fixed world and on a train
            // translating at 16 m/s, climbing and turning through ±pi.
            let t = tick as f64 * FIXED_STEP_S;
            let speed = if (40..100).contains(&tick) { 1.48 } else { 0. };
            let facing = 1.8 * (t - 0.16).clamp(0., 0.35);
            local += forward(facing) * speed * FIXED_STEP_S;
            let frame = Frame {
                origin: DVec3::new(3200. + 16. * t, 6. + 0.4 * t, 800.),
                rotation: DQuat::from_rotation_y(3.1 + 0.27 * t) * DQuat::from_rotation_x(0.025),
                door: 0.,
            };
            a.player.supported_feet(local, speed, facing);
            a.player.yaw = facing;
            body.clear();
            reference.instances(&lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
            let fixed = body[0];
            assert_eq!(fixed.flags, AGENT_PLAYER);

            a.passenger.cabin.as_mut().unwrap().frame = frame;
            let world = frame.world(local);
            a.player.yaw = frame.heading() + facing;
            a.player.supported_feet(world, speed, a.player.yaw);
            rider.set_rail_passenger(&a.passenger);
            body.clear();
            rider.instances(&lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
            let moving = body[0];
            assert_eq!(moving.flags, AGENT_PLAYER | AGENT_RAIL_RIDER);
            assert_eq!(moving.flags & u32::from(eo_sim::output::FLAG_HAZARDS), 0);
            assert_eq!(moving.pos, world.as_vec3().to_array());
            let rot = Quat::from_rotation_y(frame.heading() as f32) * Quat::from_array(fixed.rot);
            assert!(rot.dot(Quat::from_array(moving.rot)).abs() > 0.99999);
            assert!((rider.loco.yaw_rate - reference.loco.yaw_rate).abs() < 1e-8);
            assert!((rider.phase - reference.phase).abs() < 1e-8);
            assert!((moving.anim - fixed.anim).abs() < 1e-5);
            assert!((moving.steer - fixed.steer).abs() < 1e-5);
            saw_blend |= moving.steer > 1.01 && moving.steer < 1.99;
            saw_turn_step |= rider.loco.stepping_turn;
        }
        assert!(saw_blend && saw_turn_step);
        // Alighting must drop the cabin marker and not infer a turn from
        // the station's very different orientation and coordinate origin.
        a.passenger.detach();
        rider.set_rail_passenger(&a.passenger);
        a.player.supported_feet(DVec3::ZERO, 0., 0.);
        body.clear();
        rider.instances(&lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
        assert_eq!(body[0].flags, AGENT_PLAYER);
        assert_eq!(rider.loco.yaw_rate, 0.);
        assert!(!rider.loco.stepping_turn);
    }

    #[test]
    fn train_animated_hands_clear_the_aisle_post_after_release() {
        use eo_agents::library::{CookOptions, PeopleSource};
        let people = PeopleSource::from_env();
        if matches!(people, PeopleSource::Off) {
            eprintln!("optional people set unavailable, skipping skinned rail clearance");
            return;
        }
        let paths = eo_data::DataPaths::discover().unwrap();
        let mut lib = Library::load_opts(
            &paths.repo_root,
            Some(&eo_assets::default_cache_dir()),
            &people,
            CookOptions {
                lounge_motions: true,
                rich_motions: true,
                more_idles: true,
                steady_heads: true,
                realistic_gait: true,
                handheld_props: true,
                ..Default::default()
            },
        )
        .unwrap();
        crate::trains::select_jacket(&mut lib);
        assert!(lib.install_player_live_rig().unwrap());
        let mut a = Walk::new();
        let height = crate::agents::PlayerVisual::default().stature(&lib);
        a.passenger.set_shoulder(true, height);
        a.passenger.set_grip(true);
        let (id, frame) = a.net.initial("BART", a.time).unwrap();
        a.player
            .character
            .stand_at(frame.world(DVec3::new(2.1, 0.9906, 0.)));
        a.player.pitch = 0.;
        a.run(41, DVec3::ZERO, true);
        assert_eq!(a.passenger.ticket(), Some(id));
        a.run(48, DVec3::NEG_X, false);
        a.run(27, DVec3::Z, false);
        a.run(30, DVec3::ZERO, false);
        assert_eq!(a.passenger.rail_grip().unwrap().1, 1.);
        probe_rail_walk(&mut a, &lib);
        probe_seated_passenger(&mut a, &lib);
    }

    pub(in crate::trains) fn network() -> Network {
        network_with(&mut Library::default())
    }
    fn network_with(lib: &mut Library) -> Network {
        network_with_files(lib, &Default::default())
    }

    fn network_with_files(
        lib: &mut Library,
        files: &std::collections::BTreeMap<String, std::path::PathBuf>,
    ) -> Network {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let models = rail::install_replacing(lib, &root, None, true, files).unwrap();
        let b = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(),
            &|_, _| 0.,
        )
        .unwrap();
        Network::from_routes(
            lib,
            Ground::Flat,
            models,
            routes().unwrap(),
            &Datum::from_deck(&b),
            None,
            true,
        )
        .unwrap()
    }
    struct Walk {
        passenger: Journey,
        player: Player,
        world: CollisionWorld,
        net: Network,
        time: f64,
    }
    impl Walk {
        fn new() -> Self {
            Self {
                passenger: Journey::new(None, true),
                player: Player::new(DVec3::ZERO, 0.),
                world: CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1),
                net: network(),
                time: 4.,
            }
        }
        fn run(&mut self, n: usize, heading: DVec3, interact: bool) {
            for i in 0..n {
                if heading != DVec3::ZERO {
                    let local = self.passenger.cabin.as_ref().unwrap();
                    self.player.yaw = local.frame.heading() + yaw(heading);
                }
                let input = StepInput {
                    move_y: if heading == DVec3::ZERO { 0. } else { 1. },
                    interact: interact && i == 0,
                    ..Default::default()
                };
                assert!(self.passenger.advance(
                    &mut self.net,
                    self.time,
                    &mut self.player,
                    &mut self.world,
                    &input,
                    FIXED_STEP_S
                ));
                self.time += FIXED_STEP_S;
            }
        }
    }

    #[test]
    fn train_shoulder_can_hold_the_aisle_post_then_walk_past_it_without_a_camera_cut() {
        let mut a = Walk::new();
        a.passenger.set_shoulder(true, 1.75);
        a.passenger.set_grip(true);
        let (id, frame) = a.net.initial("BART", a.time).unwrap();
        a.player
            .character
            .stand_at(frame.world(DVec3::new(2.1, 0.9906, 0.)));
        a.player.pitch = 0.;
        a.run(41, DVec3::ZERO, true);
        assert_eq!(a.passenger.ticket(), Some(id));
        a.run(48, DVec3::NEG_X, false);
        a.run(27, DVec3::Z, false);
        a.run(30, DVec3::ZERO, false);
        let mut view = CameraView {
            eye: DVec3::ZERO,
            forward: DVec3::ZERO,
            roll: 0.,
            fov_deg: 0.,
            body_visible: false,
        };
        let c = a.passenger.cabin.as_ref().unwrap();
        let (target, weight) = a.passenger.rail_grip().unwrap();
        let pole = c.frame.local(target.as_dvec3());
        assert!(pole.distance(DVec3::new(-0.25, 0.9906 + 1.54, 1.0)) < 0.003);
        assert_eq!(weight, 1.);
        a.passenger.lens(&a.player, false, &mut view);
        assert!(view.body_visible && (-0.17..-0.09).contains(&c.frame.local(view.eye).x));

        a.run(5, DVec3::NEG_X, false);
        let mut previous = None::<DVec3>;
        for _ in 0..105 {
            a.run(1, DVec3::Z, false);
            a.passenger.lens(&a.player, false, &mut view);
            let frame = a.passenger.cabin.as_ref().unwrap().frame;
            let eye = frame.local(view.eye);
            assert!(view.body_visible, "cut to first person at {eye:?}");
            assert!((eye.x - pole.x).hypot(eye.z - pole.z) > 0.13);
            if let Some(old) = previous {
                assert!(eye.distance(old) < 0.17, "camera jumped {old:?} -> {eye:?}");
            }
            previous = Some(eye);
        }
        assert!(a.passenger.rail_grip().is_none());
        assert!(a.passenger.cabin.as_ref().unwrap().walk.feet().z > 3.);
    }

    #[test]
    fn train_shoulder_framing_and_grip_follow_a_moving_aisle_passenger() {
        let mut a = Walk::new();
        a.passenger.set_shoulder(true, 1.75);
        a.passenger.set_grip(true);
        let (id, frame) = a.net.initial("BART", a.time).unwrap();
        a.player
            .character
            .stand_at(frame.world(DVec3::new(2.1, 0.9906, -7.202)));
        a.player.pitch = 0.;
        a.run(41, DVec3::ZERO, true);
        assert_eq!(a.passenger.ticket(), Some(id));
        a.run(33, DVec3::NEG_X, false);
        a.run(9, DVec3::Z, false);
        assert!(a.passenger.rail_grip().is_none());
        a.run(9, DVec3::ZERO, false);
        let (_, rising) = a.passenger.rail_grip().unwrap();
        assert!(rising > 0. && rising < 0.5);
        a.run(21, DVec3::ZERO, false);

        let mut view = CameraView {
            eye: DVec3::ZERO,
            forward: DVec3::ZERO,
            roll: 1.,
            fov_deg: 0.,
            body_visible: false,
        };
        let start = a.player.character.feet();
        for time in [a.time, 42., 81.] {
            a.time = time;
            a.run(1, DVec3::ZERO, false);
            let feet = a.player.character.feet();
            let c = a.passenger.cabin.as_ref().unwrap();
            let (world, hold) = a.passenger.rail_grip().unwrap();
            let rod = c.frame.local(world.as_dvec3());
            assert!(
                (rod.x - 0.157).abs() < 0.003 && (rod.z + 6.6).abs() < 0.003,
                "{rod:?}"
            );
            assert_eq!(hold, 1.);
            a.passenger.lens(&a.player, true, &mut view);
            assert!(!view.body_visible && view.eye.distance(feet + DVec3::Y * 1.58) < 1e-5);
            a.passenger.lens(&a.player, false, &mut view);
            assert!(view.body_visible && view.roll == 0.);
            // Perspective divide at the reference aspect. Check the crown
            // and hips in image space, independent of the car's heading.
            let right = view.forward.cross(DVec3::Y).normalize();
            let up = right.cross(view.forward);
            let project = |h: f64| {
                let v = feet + DVec3::Y * h - view.eye;
                let span = 2. * v.dot(view.forward) * (view.fov_deg.to_radians() * 0.5).tan();
                (
                    0.5 + v.dot(right) * 9. / (16. * span),
                    0.5 - v.dot(up) / span,
                )
            };
            let (x, y) = project(1.75);
            assert!(
                (0.35..0.41).contains(&x) && (0.16..0.21).contains(&y),
                "head {x:.3}, {y:.3}"
            );
            assert!((0.79..0.97).contains(&project(0.95).1));
        }
        assert!(a.player.character.feet().distance(start) > 10.);
        a.run(1, DVec3::NEG_Z, false);
        let (_, release) = a.passenger.rail_grip().unwrap();
        assert!(release < 1. && release > 0.8);
        a.run(10, DVec3::NEG_Z, false);
        assert!(a.passenger.rail_grip().is_none());
        // A small sway around a narrow clearance must not repeatedly
        // toggle the avatar. Approach the same point from each direction.
        for (clearance, visible) in [
            (1.0, true),
            (0.57, true),
            (0.1, false),
            (0.57, false),
            (1.0, true),
        ] {
            a.passenger
                .cabin
                .as_mut()
                .unwrap()
                .constrain_camera(clearance, 1.);
            a.passenger.lens(&a.player, false, &mut view);
            assert_eq!(view.body_visible, visible, "clearance {clearance}");
        }
        a.passenger.set_shoulder(false, 1.75);
        a.passenger.lens(&a.player, false, &mut view);
        assert_eq!(view.fov_deg, 56.);
    }

    #[test]
    fn train_caltrain_upper_gangway_keeps_stride_and_free_look_on_either_side() {
        let mut a = Walk::new();
        let (ticket, _) = a.net.initial("Caltrain", a.time).unwrap();
        let last = a.net.lines[ticket.route].cars.len() - 1;
        let flip = |car: usize| if car == last { -1. } else { 1. };
        for (from, to) in [(last - 1, last), (last, last - 1), (1, 2), (2, 1)] {
            for ticks in [1, 2, 4] {
                let id = Ticket {
                    car: from,
                    ..ticket
                };
                let line = &a.net.lines[id.route];
                let state = line.sample_or_terminus(a.time, id.trip);
                let frame = id.frame(&a.net, state);
                let exit = if to > from { -flip(from) } else { flip(from) };
                let start = DVec3::new(0.06, 2.70, exit * (line.cars[from] * 0.5 - 0.004));
                let goal = -exit * flip(from) * flip(to);
                let half = line.cars[to] * 0.5;
                a.passenger.attach(&a.net, id, frame, None);
                a.passenger.cabin.as_mut().unwrap().walk = CarWalk::new(id.layout(&a.net), start);
                // Strafe down the car while looking out the side window.
                a.player.yaw = frame.heading() + yaw(DVec3::X);
                let input = StepInput {
                    move_x: exit,
                    ..Default::default()
                };
                let dt = ticks as f64 * FIXED_STEP_S;
                assert!(a.passenger.advance(
                    &mut a.net,
                    a.time,
                    &mut a.player,
                    &mut a.world,
                    &input,
                    dt
                ));
                a.time += dt;
                let c = a.passenger.cabin.as_ref().unwrap();
                assert_eq!(c.id, Ticket { car: to, ..ticket });
                let local = c.walk.feet();
                assert!((local.x - flip(from) * flip(to) * start.x).abs() < 1e-6);
                assert!(
                    (local.z - goal * (half - (dt * 1.48 - 0.004))).abs() < 1e-5,
                    "{from}->{to} at {ticks} ticks, lost motion at {local:?}"
                );
                assert!((a.player.ground_speed - 1.48).abs() < 1e-5);
                assert!(forward(c.local_facing).dot(DVec3::Z * -goal) > 0.999);
                assert!(
                    forward(a.player.yaw).dot(forward(frame.heading() + yaw(DVec3::X))) > 0.999
                );
                let new_id = c.id;
                a.run(3, DVec3::ZERO, false);
                assert_eq!(a.passenger.ticket(), Some(new_id));
                assert!(
                    a.passenger
                        .cabin
                        .as_ref()
                        .unwrap()
                        .walk
                        .feet()
                        .distance(local)
                        < 1e-6
                );
            }
        }
    }

    #[test]
    fn train_player_boards_sits_rides_and_exits_in_mission() {
        let mut a = Walk::new();
        let (id, frame) = a.net.initial("BART", a.time).unwrap();
        assert_eq!(id.trip, 0);
        let feet = frame.world(DVec3::new(2.1, 0.9906, 0.));
        assert!(
            a.net
                .boardable(a.time, frame.world(DVec3::new(-2.1, 0.9906, 0.)))
                .is_none()
        );
        assert!(a.net.boardable(a.time, feet + DVec3::Y * 4.).is_none());
        assert!(
            a.net
                .boardable(a.time, frame.world(DVec3::new(2.1, 0.9906, 1.2)))
                .is_none()
        );
        a.player.character.stand_at(feet);
        a.run(41, DVec3::ZERO, true);
        assert_eq!(a.passenger.cabin.as_ref().unwrap().id, id);
        let x = a.passenger.cabin.as_ref().unwrap().walk.feet().x;
        a.run((x / 1.48 * 60.).round() as usize, DVec3::NEG_X, false);
        a.run(91, DVec3::Z, false);
        let stand = a.passenger.cabin.as_ref().unwrap().walk.feet();
        assert!(stand.x.abs() < 0.045 && stand.z > 2., "{stand:?}");
        a.player.yaw = a.passenger.cabin.as_ref().unwrap().frame.heading() + yaw(DVec3::X);
        a.run(160, DVec3::ZERO, true);
        assert!(matches!(a.passenger.seat_pose(), PlayerBenchPose::Seated));
        let seat = a.passenger.cabin.as_ref().unwrap().walk.feet();
        let departure = a.net.lines[id.route].service.calls[4].arrival;
        // Follow the actual character at every fixed step, including the
        // curves between stops. Separately sample the render feed at cuts.
        for instant in [21., 42., 81., 105., 183., 221., 262., departure - 6.] {
            while a.time + FIXED_STEP_S <= instant {
                let before = a.player.character.feet();
                let now = a.time;
                a.run(1, DVec3::ZERO, false);
                let feet = a.player.character.feet();
                assert!(feet.distance(before) < 0.60, "body jump at {now}");
                let state = a.net.lines[id.route].service.trip(now, id.trip).unwrap();
                assert!(id.frame(&a.net, state).world(seat).distance(feet) < 1e-5);
                assert_eq!(a.passenger.sample_time(), Some(now));
            }
            a.time = instant;
            a.run(1, DVec3::ZERO, false);
            let s = a.net.lines[id.route]
                .service
                .trip(instant, id.trip)
                .unwrap();
            assert!(
                id.frame(&a.net, s)
                    .world(seat)
                    .distance(a.player.character.feet())
                    < 1e-5
            );
            assert_eq!(a.passenger.cabin.as_ref().unwrap().id, id);
            let p = a.player.character.feet();
            let mut visible = vec![];
            a.net.append([p.x, p.z, 0.], instant, &mut visible, None);
            assert!(visible.iter().any(|g| {
                Vec3::from(g.pos)
                    .as_dvec3()
                    .distance(id.frame(&a.net, s).origin)
                    < 0.001
            }));
        }
        a.run(168, DVec3::ZERO, true);
        assert_eq!(a.passenger.cabin.as_ref().unwrap().walk.feet(), stand);
        a.run(91, DVec3::NEG_Z, false);
        a.time = departure + 4.;
        a.run(1, DVec3::ZERO, false);
        for _ in 0..110 {
            if !a.passenger.cabin() {
                break;
            }
            let before = a.player.character.feet();
            a.run(1, DVec3::X, false);
            assert!(
                before.distance(a.player.character.feet()) < 0.085,
                "gap at the threshold"
            );
        }
        assert!(!a.passenger.cabin());
        let destination = a.player.character.feet();
        assert!(feet.distance(destination) > 2800.);
        assert_eq!(a.passenger.platform.as_ref().unwrap().stop, 4);
        a.time += 35.;
        a.run(1, DVec3::ZERO, false);
        assert!(destination.distance(a.player.character.feet()) < 0.005);
        assert_eq!(a.player.mode, eo_player::Mode::OnFoot);
    }

    #[test]
    fn train_releasing_the_stick_over_the_threshold_preserves_facing() {
        let mut a = Walk::new();
        a.passenger = Journey::new(Some("BART"), true);
        assert!(a.passenger.needs_actor_height());
        a.passenger.set_actor_height(1.82);
        a.run(1, DVec3::ZERO, false);
        let door = a.passenger.cabin.as_ref().unwrap().frame.door;
        assert!(door.abs() >= 0.999);
        for _ in 0..95 {
            if a.passenger.cabin.as_ref().unwrap().exit.is_some() {
                break;
            }
            a.run(1, DVec3::X * door, false);
        }
        assert!(a.passenger.cabin.as_ref().unwrap().exit.is_some());
        let facing = forward(a.player.facing_yaw);
        for _ in 0..32 {
            let aboard = a.passenger.cabin();
            let claimed = a.passenger.advance(
                &mut a.net,
                a.time,
                &mut a.player,
                &mut a.world,
                &StepInput::default(),
                FIXED_STEP_S,
            );
            // Embarcadero hands control back to its collision deck after
            // the last crossing step. It must not keep claiming the player.
            assert_eq!(claimed, aboard);
            a.time += FIXED_STEP_S;
            assert!(forward(a.player.facing_yaw).dot(facing) > 0.999);
        }
        assert!(!a.passenger.cabin());
        assert!(!a.passenger.active());
        assert!(a.player.character.grounded);
    }

    #[test]
    fn train_station_to_station_walk_sit_ride_alight_and_reboard_all_directions() {
        let mut a = Walk::new();
        for route in 0..a.net.lines.len() {
            let line = &a.net.lines[route];
            let service = line.service.clone();
            let name = format!("{} {}", line.r.line, line.r.direction);
            let tier = line.tier();
            let (start, leave) = service.call_times(0, 0).unwrap();
            let (arrive, _) = service.call_times(0, 1).unwrap();
            a.time = start + 4.;
            a.passenger = Journey::new(None, true).with_platform(Some((route, 0)));
            a.run(40, DVec3::ZERO, true);
            let cabin = a.passenger.cabin.as_ref().unwrap();
            let id = cabin.id;
            assert_eq!((id.route, id.trip), (route, 0), "{name}");
            let entrance = cabin.walk.feet();
            let inward = -DVec3::X * entrance.x.signum();
            assert!(
                forward(a.player.facing_yaw).dot(cabin.frame.rotation * inward) > 0.99,
                "{name}"
            );
            let to_aisle = (entrance.x.abs() / (1.48 * FIXED_STEP_S)).round() as usize;
            a.run(to_aisle, inward, false);
            let along = match tier {
                0 => DVec3::Z,
                1 => DVec3::Z * entrance.z.signum(),
                _ => -DVec3::Z * entrance.z.signum(),
            };
            a.run(82, along, false);
            let cabin = a.passenger.cabin.as_ref().unwrap();
            let stand = cabin.walk.feet();
            assert!(
                stand.x.abs() < 0.03 && (stand - entrance).dot(along) > 1.9,
                "{name}: {stand:?}"
            );
            a.player.yaw = cabin.frame.heading() + yaw(DVec3::X);
            a.run(165, DVec3::ZERO, true);
            assert!(
                matches!(a.passenger.seat_pose(), PlayerBenchPose::Seated),
                "{name}: {stand:?}"
            );
            let seat = a.passenger.cabin.as_ref().unwrap().walk.feet();
            let origin = a.player.character.feet();
            // Run the whole leg without skipping clock time. Curves and
            // grades move the seat in world space, never relative to the car.
            while a.time < (leave + arrive) * 0.5 {
                let before = a.player.character.feet();
                let now = a.time;
                a.run(1, DVec3::ZERO, false);
                let feet = a.player.character.feet();
                let state = service.trip(now, id.trip).unwrap();
                assert!(id.frame(&a.net, state).world(seat).distance(feet) < 1.0e-5);
                assert!(before.distance(feet) < 1.5, "{name} body jump at {now}");
            }
            let underway = a.passenger.cabin.as_ref().unwrap();
            assert!(
                underway.frame.door.abs() < 0.001
                    && origin.distance(a.player.character.feet()) > 10.,
                "{name}"
            );
            assert!(
                underway
                    .frame
                    .world(seat)
                    .distance(a.player.character.feet())
                    < 1.0e-5
            );
            assert!(a.player.character.grounded);
            let mut view = CameraView {
                eye: DVec3::ZERO,
                forward: DVec3::Z,
                fov_deg: 0.,
                roll: 0.,
                body_visible: true,
            };
            a.passenger.lens(&a.player, false, &mut view);
            assert!(
                !view.body_visible
                    && (view.eye.y - a.player.character.feet().y - 1.14).abs() < 1.0e-5
            );
            a.run(165, DVec3::ZERO, true);
            assert_eq!(a.passenger.cabin.as_ref().unwrap().walk.feet(), stand);
            a.run(82, -along, false);
            while a.time < arrive + 3. {
                let before = a.player.character.feet();
                let now = a.time;
                a.run(1, DVec3::ZERO, false);
                let feet = a.player.character.feet();
                assert!(before.distance(feet) < 1.5, "{name} body jump at {now}");
                assert!(a.player.character.grounded);
                assert_eq!(a.passenger.ticket(), Some(id));
            }
            let door = a.passenger.cabin.as_ref().unwrap().frame.door;
            for _ in 0..115 {
                if !a.passenger.cabin() {
                    break;
                }
                let p = a.player.character.feet();
                a.run(1, DVec3::X * door, false);
                assert!(
                    a.player.character.feet().distance(p) < 0.09,
                    "{name} jump on exit"
                );
            }
            assert!(!a.passenger.cabin(), "{name} failed to alight");
            let before = a.player.character.feet();
            a.run(40, DVec3::ZERO, true);
            let boarded = a.passenger.cabin.as_ref().unwrap();
            assert_eq!(boarded.id, id, "{name}");
            assert!(before.distance(a.player.character.feet()) < 1.55, "{name}");
            assert!(boarded.walk.seat_pose().is_none());
            assert!(!a.passenger.start_platform(&a.net, route, 0, &mut a.player));
        }
    }

    #[test]
    fn train_passenger_and_camera_hold_their_actual_terminus() {
        let mut a = Walk::new();
        let mut lines = std::collections::HashSet::new();
        for route in 0..a.net.lines.len() {
            let l = &a.net.lines[route];
            let name = l.r.line.clone();
            let direction = l.r.direction;
            let (_, end) = l.service.trip_bounds(0).unwrap();
            let id = Ticket {
                route,
                trip: 0,
                car: 0,
            };
            let frame = id.frame(&a.net, l.service.trip(end - 4., 0).unwrap());
            a.passenger.attach(&a.net, id, frame, None);
            a.time = end - 4.;
            a.run(1, DVec3::ZERO, false);
            let feet = a.player.character.feet();
            let mut trip = Some(0);
            let pose = a
                .net
                .follow(&name, direction, a.time, 0, &mut trip)
                .unwrap();
            a.time = end + 91.;
            a.run(1, DVec3::ZERO, false);
            assert_eq!(a.player.character.feet(), feet);
            assert_eq!(a.passenger.cabin.as_ref().unwrap().id, id);
            assert_eq!(
                a.net
                    .follow(&name, direction, a.time, 0, &mut trip)
                    .unwrap(),
                pose
            );
            let mut visible = Vec::new();
            a.net
                .append([feet.x, feet.z, 0.], a.time, &mut visible, None);
            assert!(
                visible
                    .iter()
                    .any(|b| Vec3::from(b.pos).as_dvec3() == frame.origin
                        && b.clip_phase.abs() == 1.)
            );
            a.passenger.detach();
            a.net.release_train(feet + DVec3::X * 400., a.time);
            assert_eq!(a.net.retained, None);
            lines.insert((name, direction));
        }
        assert_eq!(lines.len(), 16);
    }

    #[test]
    fn train_every_call_has_a_station_start_at_a_working_door() {
        let mut a = Walk::new();
        let mut count = 0;
        let mut failed = vec![];
        for route in 0..a.net.lines.len() {
            let l = &a.net.lines[route];
            for (stop, station) in l.r.stops.iter().enumerate() {
                let time = l.service.call_times(0, stop).unwrap().0 + 4.;
                let label = format!("{} {} {}", l.r.line, l.r.direction, station.name);
                a.passenger.detach();
                if !a
                    .passenger
                    .start_platform(&a.net, route, stop, &mut a.player)
                {
                    failed.push(format!("{label} no waiting position"));
                    continue;
                }
                let p = a.player.character.feet();
                let Some((id, frame)) = a.net.boardable(time, p) else {
                    failed.push(format!("{label} cannot board at {p:?}"));
                    continue;
                };
                if id.route != route || id.trip != 0 {
                    failed.push(format!("{label} wrong train {id:?}"));
                    continue;
                }
                let facing = forward(a.player.yaw);
                assert!((frame.rotation * DVec3::X * frame.door).dot(facing) < -0.999);
                count += 1;
            }
        }
        assert!(
            failed.is_empty(),
            "{} missing entries {failed:#?}",
            failed.len()
        );
        assert_eq!(count, 321);
    }

    #[test]
    fn train_every_call_streams_its_car_and_trajectory_is_continuous() {
        let mut net = network();
        let mut calls = 0;
        let mut legs = 0;
        for route in 0..net.lines.len() {
            let n = net.lines[route].service.calls.len();
            let mut out = vec![];
            for stop in 0..n {
                let l = &net.lines[route];
                let (arr, dep) = l.service.call_times(0, stop).unwrap();
                let time = arr + 4.;
                let state = l.service.trip(time, 0).unwrap();
                assert_eq!(state.stop, stop);
                assert_eq!((state.speed, state.doors), (0., 1.));
                let car = l.car(state, 0);
                let name = l.r.line.clone();
                let p = Vec3::from(car.pos).as_dvec3();
                if stop + 1 < n {
                    let (end, _) = l.service.call_times(0, stop + 1).unwrap();
                    let mut now = dep;
                    let mut prev = l.service.trip(now, 0).unwrap();
                    while now < end {
                        let nt = (now + 0.25).min(end);
                        let s = l.service.trip(nt, 0).unwrap();
                        assert!(
                            s.distance >= prev.distance
                                && s.distance - prev.distance <= 27. * (nt - now) + 1e-6
                        );
                        assert!(s.speed == 0. || s.doors == 0.);
                        let p = l.car(s, 0);
                        let q = l.car(prev, 0);
                        assert!(
                            Vec3::from(p.pos).distance(Vec3::from(q.pos)) < 9.,
                            "{name} stop {stop} time {nt}"
                        );
                        now = nt;
                        prev = s;
                    }
                    legs += 1;
                }
                out.clear();
                net.append([p.x, p.z, 0.], time, &mut out, None);
                assert!(
                    out.iter().any(|a| a.model == car.model && a.pos == car.pos),
                    "{name} {stop}"
                );
                calls += 1;
            }
        }
        assert_eq!((calls, legs), (321, 305));
    }
}
