//! The presentation of an F interaction follows fixed player ticks. The collision world
//! resolves both the route and the final handoff to the same vehicle.
use eo_agents::{library::Library, occupants::{self, openings, Posture}};
use eo_agents::npc_live_motion::pull_out::PullOut;
use eo_player::{BoardingTarget, CollisionWorld, Mode, Player, StepInput, character::Character, harbour::{DeckPose, Motor}};
use glam::{DQuat, DVec3};

const WALK_MPS: f64 = 1.65;
const CAR_ENTRY_SECONDS: f64 = 1.57;
const CAR_EXIT_SECONDS: f64 = 2.0;
/// (`--car-openings`) The hand on the part while it starts to move, then back to the side.
const PULL_SECONDS: f64 = 0.45;
const RELEASE_SECONDS: f64 = 0.3;

#[derive(Clone, Copy)]
pub struct Frame {
    pub driver: Option<DriverFrame>,
    pub position: DVec3,
    pub orientation: DQuat,
    pub posture: Option<Posture>,
    pub walk_metres: f64,
    pub walk_speed: f64,
    pub door: Option<(usize, f32)>,
}

enum Target {
    Car { index: usize, entering: bool, seat: DVec3, seat_height: f32, station: DVec3, side: f64, route: Vec<DVec3>, length: f64 },
    Boat { index: usize, action: BoardingTarget, start_on_deck: bool, start: DVec3, climb: Option<Climb>, travel_time: f64, jet: bool },
    /// (`--car-openings`) Walk to a part's mark, reach for it and work it (`occupants::openings`).
    Part { route: Vec<DVec3>, length: f64, face: f64 },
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
    target: Target,
    started: u64,
    duration: f64,
    yaw: f64,
}

fn yaw_of(d: DVec3, fallback: f64) -> f64 {
    if d.x.hypot(d.z) > 0.001 { d.x.atan2(d.z) } else { fallback }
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

fn clear_walk(world: &CollisionWorld, from: DVec3, to: DVec3) -> bool {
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
    Some(Frame { driver: None, position, orientation: boat.rotation, posture: Some(posture), walk_metres: 0.0, walk_speed: 0.0, door: None })
}

impl Transfer {
    pub fn start(player: &Player, world: &CollisionWorld, library: &Library, drawn: Option<&str>) -> Option<Self> {
        let from = player.character.feet();
        let started = player.ticks;
        let yaw = player.facing_yaw;
        if let Some((index, action)) = player.boarding_target(world) {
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
            return Some(Self { driver: None, pull: None, target: Target::Boat { index, action, start_on_deck, start, climb, travel_time, jet }, started, duration, yaw });
        }
        let (index, entering) = match player.mode {
            Mode::OnFoot if player.lift.is_none() && player.aboard_boat(world).is_none() => (player.nearby_vehicle(world)?, true),
            Mode::Driving(i) => (i, false),
            _ => return None,
        };
        let car = &player.vehicles[index];
        if car.forward_speed(world).abs() > 0.5 { return None; }
        let model = library.model(drawn.unwrap_or(car.spec.config.model.body()))?;
        let scale = eo_data::groundscale::vehicles();
        let cabin = library.meta.driver_cabins.get(&model)?;
        let seat = DVec3::from_array(cabin.seat.map(f64::from)) * scale;
        let hinge = library.models[model as usize].driver_door;
        let side = if hinge[0] < 0.0 { -1.0 } else { 1.0 };
        let (lo, hi) = (DVec3::from_array(cabin.min.map(f64::from)) * scale, DVec3::from_array(cabin.max.map(f64::from)) * scale);
        let edge = if side > 0.0 { hi.x } else { lo.x };
        let (station_x, station_z) = if let Some(mark) = cabin.handle {
            let handle = DVec3::from_array(mark.map(f64::from)) * scale;
            let reach = eo_data::groundscale::people();
            (handle.x + side * f64::from(occupants::HANDLE_STANDOFF) * reach,
                handle.z - f64::from(occupants::HANDLE_SETBACK) * reach)
        } else {
            (edge + side * 0.46, if side * seat.x < 0.0 { f64::from(hinge[2]) * scale - 0.4 } else { seat.z + 0.10 })
        };
        let estimate = car.datum(world) + car.pose(world).1 * DVec3::new(station_x, 0.0, station_z);
        let station = player.vehicle_footing(world, index, estimate)?;
        let route = if entering { approach(player, world, index, station, side, lo, hi)? } else { vec![station] };
        let length: f64 = route.windows(2).map(|p| p[0].distance(p[1])).sum();
        let target = Target::Car { index, entering, seat, seat_height: cabin.seat[1], station, side, route, length };
        let action_time = if entering { CAR_ENTRY_SECONDS } else { CAR_EXIT_SECONDS };
        Some(Self { driver: None, pull: None, target, started, duration: length / WALK_MPS + action_time, yaw })
    }

    /// (`--car-openings`) The walk to `station` on car `index` and the hand's work there, facing
    /// `look` (world, level). Returns the walk's time with it: the part's own wait.
    pub fn hand(player: &Player, world: &CollisionWorld, index: usize, station: DVec3, look: DVec3, local_side: f64,
        min: DVec3, max: DVec3) -> Option<(Self, f64)> {
        let station = player.vehicle_footing(world, index, station)?;
        let from = player.character.feet();
        let route = if clear_walk(world, from, station) { vec![from, station] }
            else { approach(player, world, index, station, local_side, min, max)? };
        let length: f64 = route.windows(2).map(|p| p[0].distance(p[1])).sum();
        let walk = length / WALK_MPS;
        let target = Target::Part { route, length, face: yaw_of(look, player.facing_yaw) };
        let duration = walk + f64::from(openings::HAND_S) + PULL_SECONDS + RELEASE_SECONDS;
        Some((Self { driver: None, pull: None, target, started: player.ticks, duration, yaw: player.facing_yaw }, walk))
    }

    /// Check both standing positions before the car changes hands. The player
    /// steps back from the door while the driver gets both feet on the ground.
    pub fn with_driver(mut self, body: eo_agents::GpuAgent, player: &Player, world: &CollisionWorld) -> Option<Self> {
        let Target::Car {index, entering:true, station, side, ..} = self.target else {return None};
        let car = &player.vehicles[index];
        let rotation = car.pose(world).1;
        let datum = car.datum(world);
        let landing = [-1.05, 1.05].into_iter().find_map(|along| {
            let at = station + rotation * DVec3::new(side * 0.20, 0., along);
            player.vehicle_footing(world,index,at).filter(|&feet| clear_walk(world,station,feet))
        })?;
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
            self.duration = length / WALK_MPS + f64::from(take.end_s());
            self.pull = Some(take);
        }
        self
    }

    pub fn driver_landing(&self) -> Option<DVec3> { self.driver.map(|d| d.landing) }

    pub fn expired(&self, player: &Player) -> bool { self.elapsed(player) >= self.duration }
    fn elapsed(&self, player: &Player) -> f64 { (player.ticks - self.started) as f64 * eo_player::tuning::FIXED_STEP_S }

    pub fn frame(&self, player: &Player, world: &CollisionWorld) -> Option<Frame> {
        let time = self.elapsed(player).min(self.duration);
        let mut frame = Frame { driver: None, position: DVec3::ZERO, orientation: DQuat::from_rotation_y(self.yaw),
            posture: None, walk_metres: 0.0, walk_speed: WALK_MPS, door: None };
        match &self.target {
            Target::Part { route, length, face } => {
                let walk_time = length / WALK_MPS;
                let facing = DQuat::from_rotation_y(*face);
                if time < walk_time {
                    frame.walk_metres = time * WALK_MPS;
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
                    frame.posture = Some(Posture::TakeHelm { fishing: false, progress: reach });
                }
            }
            Target::Car { index, entering, seat, seat_height, station, side, route, length } => {
                let car = player.vehicles.get(*index)?;
                let rotation = car.pose(world).1;
                let at = car.datum(world) + rotation * *seat;
                let walk_time = length / WALK_MPS;
                let door_facing = rotation * DQuat::from_rotation_y(-side * std::f64::consts::FRAC_PI_2);
                let approach_facing = |time: f64, remaining: f64, direction: DVec3| {
                    let look = DQuat::from_rotation_y(self.yaw).slerp(DQuat::from_rotation_y(yaw_of(direction, self.yaw)),
                        f64::from(occupants::smooth(0.0, 0.16, time as f32)));
                    let turn = occupants::smooth(0.0, 0.22, time as f32) * (1.0 - occupants::smooth(0.0, 0.38, remaining as f32));
                    look.slerp(door_facing, f64::from(turn))
                };
                if time < walk_time {
                    frame.walk_metres = time * WALK_MPS;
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
                        if time < self.duration && let Some(driver) = self.driver {
                            let mut body = driver.body;
                            body.pos = them.as_vec3().to_array();
                            body.rot = turned(scene.driver.yaw).as_quat().to_array();
                            frame.driver = Some(DriverFrame { body, posture: Posture::car_entry(scene.driver_entry, *seat_height) });
                        }
                        return Some(frame);
                    }
                    let extra = if self.driver.is_some() { CLEAR_DOOR_S } else { 0.0 };
                    let t = ((time - walk_time - extra) / (self.duration - walk_time - extra)).clamp(0.0, 1.0) as f32;
                    // The door stays open between the two people.
                    let phase = if self.driver.is_some() { 0.32 + 0.68 * t } else if *entering { t } else { 1.0 - t };
                    let sit = f64::from(occupants::settling(phase));
                    frame.posture = Some(Posture::car_entry(phase, *seat_height));
                    frame.walk_speed = 0.0;
                    frame.position = station.lerp(at, sit) + rotation * occupants::sill_offset(sit as f32).as_dvec3() * eo_data::groundscale::people();
                    let facing = rotation * DQuat::from_rotation_y(-side * std::f64::consts::FRAC_PI_2 * (1.0 - sit));
                    let last_step = route.iter().rev().nth(1).map_or(DVec3::ZERO, |p| *station - *p);
                    frame.orientation = if *entering { approach_facing(walk_time, 0.0, last_step).slerp(facing, f64::from(occupants::smooth(0.0, 0.16, t))) } else { facing };
                    frame.door = Some((*index, occupants::door_fraction(phase)));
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
        match self.target {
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
    use eo_agents::library::{CookOptions, PeopleSource};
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
        let source = PeopleSource::from_env();
        if matches!(source, PeopleSource::Off) { return; }
        let lib = Library::load_opts(&repo, Some(&eo_assets::default_cache_dir()), &source,
            CookOptions { vehicle_poses: true, ..Default::default() }).unwrap();
        let yaw = yaw_of(-outward, 0.0);
        let mut person = GpuAgent { model: lib.meta.player_model, rot: glam::Quat::from_rotation_y(yaw as f32).to_array(), scale: scale as f32, ..Default::default() };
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

    #[test]
    fn entry_from_the_passenger_side_walks_around_each_playable_car() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let lib = Library::load_opts(&repo, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off,
            CookOptions { vehicle_poses: true, ..Default::default() }).unwrap();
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
