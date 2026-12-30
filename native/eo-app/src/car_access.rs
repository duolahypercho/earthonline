//! Local driver transfers use the player s fixed ticks for both the body and door.

use eo_agents::library::Library;
use eo_agents::occupants::openings;
use eo_agents::vehicle_rig;
use eo_player::tuning::FIXED_STEP_S;
use eo_player::vehicle::Vehicle;
use eo_player::world::CollisionWorld;
use eo_player::{Mode, Player, StepInput};
use glam::DVec3;


const STATIONARY_MPS: f64 = 0.3;
/// How far (m) someone who has just got out may shift and still be the one who gets back in with F.
const BACK_IN_M: f64 = 0.6;

/// The car whose door the player has just got out of, still standing where that put them: F is for its
/// seat again, not for the door or lid they happen to stand nearest to.
fn back_in(left: Option<(usize, DVec3)>, feet: DVec3) -> Option<usize> {
    left.filter(|(_, at)| feet.distance(*at) < BACK_IN_M).map(|(i, _)| i)
}

#[derive(Default)]
pub struct CarAccess {
    pub boarding: Option<crate::boarding::Transfer>,
    /// (`--car-openings`) The body each car in the store was read from, and the tick it last moved.
    bodies: std::collections::BTreeMap<usize, String>,
    stepped: u64,
    /// Each tracked car's velocity at that tick, for the sway of what hangs loose.
    speeds: std::collections::BTreeMap<usize, DVec3>,
    /// (`--car-openings`) The driver is braking to get out; whether the throttle has been down since.
    leaving: Option<bool>,
    /// The car just got out of, and where that put the player (`back_in`).
    left: Option<(usize, DVec3)>,
    pub selected_part: Option<(usize, usize)>,
}

/// Above this the doors of a car that moves off swing shut, m/s.
const DRIVE_OFF_MPS: f64 = 2.0;

/// What `F` in a car comes to this tick (`CarAccess::brake_to_leave`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Leave {
    /// Nothing asked, or `F` at rest: as it always was.
    Drive,
    /// They changed their mind.
    Stay,
    Brake,
    GetOut,
}

/// `held`: braking to get out, and whether the throttle has been down ever since `F`.
fn leave_step(held: Option<bool>, f: bool, throttle: bool, rolling: bool, rigged: bool) -> (Option<bool>, Leave) {
    match held {
        Some(was_down) if f || (throttle && !was_down) => (None, Leave::Stay),
        Some(was_down) if rolling => (Some(was_down && throttle), Leave::Brake),
        Some(_) => (None, Leave::GetOut),
        None if f && rolling && rigged => (Some(throttle), Leave::Brake),
        None => (None, Leave::Drive),
    }
}

/// The store's parts for vehicle `i`, read afresh when another body stands there. Its rig.
fn track(bodies: &mut std::collections::BTreeMap<usize, String>, store: &mut openings::Store, library: &Library,
    visual: &crate::agents::PlayerVisual, i: usize, car: &Vehicle) -> Option<std::sync::Arc<vehicle_rig::Rig>> {
    let body = visual.override_body(i).unwrap_or(car.spec.config.model.body());
    let rig = vehicle_rig::of(library, body)?;
    let key = format!("{body}/{:?}", car.body);
    if bodies.get(&i) != Some(&key) {
        bodies.insert(i, key);
        store.forget(i);
        store.cars.insert(i, openings::Car::of(&rig));
    }
    Some(rig)
}

/// (`--car-openings`) The open parts of the drawn cars (`drawn`: vehicle index, instance): each
/// instance gets its place in `clip`, and the rows for the joint palette come back (none: nothing
/// is open). `door`: the transfer's swing of a driver's door.
pub fn draw_openings(extras: &mut [eo_agents::GpuAgent], drawn: &[(usize, usize)], door: Option<(usize, f32)>) -> Vec<[f32; 4]> {
    if !openings::on() {
        return Vec::new();
    }
    let (rows, places) = openings::live().rows(drawn, door);
    for &(instance, place) in &places {
        if let Some(car) = extras.get_mut(instance) {
            car.clip = (car.clip & ((1 << openings::CLIP_SHIFT) - 1)) | (place << openings::CLIP_SHIFT);
        }
    }
    if places.is_empty() { Vec::new() } else { rows }
}

impl CarAccess {
    pub fn is_active(&self) -> bool {
        self.boarding.is_some()
    }

    pub fn cancel(&mut self) {
        self.boarding = None;
        self.leaving = None;
        self.left = None;
    }

    /// (`--car-openings`) The parts move with the player's fixed ticks; F by a part that is not
    /// the driver's door sends the player to work it, and the prompt says so.
    /// Uses the same moving hand point and eligibility as the transfer.
    pub fn part_hint(&self, player: &Player, world: &CollisionWorld, i: usize) -> Option<(usize, DVec3, &'static str)> {
        if !openings::on() { return None; }
        let feet = player.character.feet();
        let car = player.vehicles.get(i)?;
        if back_in(self.left, feet) == Some(i) || car.forward_speed(world).abs() > STATIONARY_MPS { return None; }
        let store = openings::live();
        let parts = store.cars.get(&i)?;
        let scale = eo_data::groundscale::vehicles();
        let rotation = car.pose(world).1;
        let datum = car.datum(world);
        let (k, open) = parts.pick(((rotation.inverse() * (feet - datum)) / scale).as_vec3())?;
        let (part, state) = parts.parts.get(k)?;
        Some((k, datum + rotation * (part.hand_at(state.t).as_dvec3() * scale), part.label(open)))
    }

    fn openings(&mut self, player: &mut Player, world: &CollisionWorld, library: &Library, visual: &crate::agents::PlayerVisual, input: &mut StepInput) {
        let dt = (player.ticks.saturating_sub(self.stepped) as f64 * FIXED_STEP_S) as f32;
        self.stepped = player.ticks;
        // one guard, borrowed by field: the prompt and a car's part at once
        let store = &mut *openings::live();
        // another car in a gone car's place starts with its doors shut
        let stale: Vec<usize> = self.bodies.iter().filter(|(i, key)| player.vehicles.get(**i).is_none_or(|car| {
            !key.ends_with(&format!("{:?}", car.body))
        })).map(|(i, _)| *i).collect();
        for i in stale {
            self.bodies.remove(&i);
            self.speeds.remove(&i);
            store.forget(i);
        }
        // the car the player drives is tracked, so that a crash finds its parts
        if let Mode::Driving(i) = player.mode && let Some(car) = player.vehicles.get(i) {
            track(&mut self.bodies, store, library, visual, i, car);
        }
        let scale = eo_data::groundscale::vehicles();
        for (&i, cabin) in &mut store.cars {
            let Some(car) = player.vehicles.get(i) else { continue };
            if car.forward_speed(world).abs() > DRIVE_OFF_MPS {
                cabin.drive_off();
            }
            let turn = car.pose(world).1;
            let v = turn * DVec3::Z * car.forward_speed(world);
            let was = self.speeds.insert(i, v).unwrap_or(v);
            if dt > 0.0 {
                cabin.sway((turn.inverse() * ((v - was) / f64::from(dt))).as_vec3());
            }
        }
        store.step(dt);
        store.fall(f64::from(dt), scale, |i| player.vehicles.get(i).map(|car| {
            let turn = car.pose(world).1;
            (car.datum(world), turn, turn * DVec3::Z * car.forward_speed(world))
        }));
        store.said = (store.said - dt).max(0.0);
        if store.said == 0.0 {
            store.prompt = None;
        }
        // the far door of a get-in or get-out across the seats
        if let Some((i, slot, t)) = self.boarding.as_ref().and_then(|b| b.scripted(player)) {
            if let Some(car) = player.vehicles.get(i) {
                track(&mut self.bodies, store, library, visual, i, car);
            }
            store.set(i, slot, t);
        }
        if self.boarding.is_some() || player.mode != Mode::OnFoot || player.lift.is_some() {
            return;
        }
        let scale = eo_data::groundscale::vehicles();
        let feet = player.character.feet();
        let wanted = self.selected_part.take();
        if wanted.is_none() && back_in(self.left, feet).is_some_and(|i| player.vehicles.get(i).is_some_and(|car| car.forward_speed(world).abs() <= STATIONARY_MPS)) {
            if input.vehicle_toggle {
                self.left = None; // with no way to the seat, the next F is for the doors
            }
            return;
        }
        self.left = None;
        let mut near = None;
        for (i, car) in player.vehicles.iter().enumerate() {
            let datum = car.datum(world);
            if feet.distance(datum) > 6.0 || car.forward_speed(world).abs() > STATIONARY_MPS {
                continue;
            }
            let Some(rig) = track(&mut self.bodies, store, library, visual, i, car) else { continue };
            let rotation = car.pose(world).1;
            let local = ((rotation.inverse() * (feet - datum)) / scale).as_vec3();
            let Some(parts) = store.cars.get(&i) else { continue };
            if let Some((k, open)) = parts.pick(local)
                && wanted == Some((i, k)) && player.in_reach(world, i) {
                near = Some((i, k, open, rig.size, datum, rotation));
                break;
            }
        }
        if wanted.is_some() && near.is_none() {
            input.vehicle_toggle = false;
            player.clear_vehicle_toggle();
        }
        let Some((i, k, open, (lo, hi), datum, rotation)) = near else { return };
        let Some((part, state)) = store.cars.get_mut(&i).and_then(|c| c.parts.get_mut(k)) else { return };
        if !input.vehicle_toggle {
            return;
        }
        // where the arm really reaches it from; a post or a wall at one mark, another
        let held = if state.t > 0.5 && matches!(part.opening.kind, eo_data::vehicle_profile::OpeningKind::Door | eo_data::vehicle_profile::OpeningKind::Slide) { state.t } else { 0.0 };
        let walk = crate::boarding::stands(library, part, held).into_iter().find_map(|(mark, crouch)| {
            let side = if mark.x < 0.0 { -1.0 } else { 1.0 };
            crate::boarding::Transfer::hand(player, world, i, datum + rotation * (mark.as_dvec3() * scale), rotation * -part.out.as_dvec3(), side,
                lo.as_dvec3() * scale, hi.as_dvec3() * scale, part, crouch)
        });
        input.vehicle_toggle = false;
        player.clear_vehicle_toggle();
        let Some((walk, seconds)) = walk else {
            store.prompt = Some("No room to open it here");
            store.said = 2.0;
            return;
        };
        state.command(open, seconds as f32 + openings::HAND_S);
        self.boarding = Some(walk);
    }

    /// (`--car-openings`) `F` in a rolling car, an automatic's own creep included: the driver
    /// brakes to a stop, still steering, and then gets out as at rest. A second `F` or a fresh
    /// press of the throttle keeps them in. The pedals to hold meanwhile.
    fn brake_to_leave(&mut self, player: &mut Player, world: &CollisionWorld, library: Option<&Library>, visual: &crate::agents::PlayerVisual, input: &mut StepInput) -> Option<StepInput> {
        let Mode::Driving(i) = player.mode else {
            self.leaving = None;
            return None;
        };
        let rolling = player.vehicles[i].forward_speed(world).abs() > 0.5;
        let pressed = input.throttle > 0.1;
        let rigged = library.is_some_and(|lib| lib.meta.vehicle_poses
            && lib.model(visual.vehicle_body(i, &player.vehicles[i])).is_some_and(|m| lib.meta.driver_cabins.contains_key(&m)));
        let (held, step) = leave_step(self.leaving, input.vehicle_toggle, pressed, rolling, rigged);
        self.leaving = held;
        match step {
            Leave::Drive => return None,
            Leave::Stay => {
                input.vehicle_toggle = false;
                player.clear_vehicle_toggle();
                return None;
            }
            Leave::GetOut => {
                input.vehicle_toggle = true;
                return None;
            }
            Leave::Brake => {}
        }
        // both pedals: the service brake, whichever way the car rolls
        Some(StepInput { throttle: 1.0, brake: 1.0, handbrake: false, vehicle_toggle: false, ..*input })
    }

    pub fn advance_all(&mut self, player: &mut Player, world: &mut CollisionWorld, library: Option<&Library>, visual: &crate::agents::PlayerVisual, mut input: StepInput, dt: f64) -> usize {
        // (`--car-openings`) a second F gives a get-in up until the first foot is in
        if openings::on() && input.vehicle_toggle && let Some(transfer) = &mut self.boarding {
            transfer.cancel(player);
            input.vehicle_toggle = false;
            player.clear_vehicle_toggle();
        }
        if openings::on() && let Some(library) = library {
            self.openings(player, world, library, visual, &mut input);
        }
        if openings::on() && self.boarding.is_none() && let Some(steer) = self.brake_to_leave(player, world, library, visual, &mut input) {
            player.clear_pending_taps();
            return player.advance(world, &steer, dt);
        }
        if self.boarding.is_none() && input.vehicle_toggle && player.lift.is_none() {
            if player.mode == Mode::OnFoot && player.nearby_bicycle(world).is_some() && player.nearby_boat(world).is_none() {
                return player.advance(world, &input, dt);
            }
            let i = match player.mode {
                Mode::Driving(i) => Some(i),
                Mode::OnFoot => player.nearby_vehicle(world),
                _ => None,
            };
            let drawn = i.and_then(|i| visual.override_body(i));
            self.boarding = library.and_then(|lib| crate::boarding::Transfer::start(player, world, lib, drawn));
            // Only a rigged car can have a rejected door route. Bodies without a
            // seat anchor use the same instant toggle for entering and leaving.
            let animated = library.is_some_and(|lib| lib.meta.vehicle_poses && i.is_some_and(|idx| {
                let body = visual.vehicle_body(idx, &player.vehicles[idx]);
                lib.model(body).is_some_and(|model| lib.meta.driver_cabins.contains_key(&model))
            }));
            // (`--car-openings`) seated and stopped with no way out: say why
            if openings::on() && self.boarding.is_none() && animated && matches!(player.mode, Mode::Driving(i) if player.vehicles[i].forward_speed(world).abs() <= 0.5) {
                let mut store = openings::live();
                store.prompt = Some("Both doors are blocked");
                store.said = 2.0;
            }
            if self.boarding.is_none() && animated
                && i.is_some() && (matches!(player.mode, Mode::Driving(i) if player.vehicles[i].forward_speed(world).abs() <= 0.5) || player.mode == Mode::OnFoot)
                && player.nearby_boat(world).is_none() {
                // Keep the door closed when its standing point or the path to it is obstructed.
                input.vehicle_toggle = false;
                player.clear_vehicle_toggle();
            }
        }
        // a move key gives a pull up
        if (input.move_x != 0.0 || input.move_y != 0.0) && let Some(transfer) = &mut self.boarding {
            transfer.cancel(player);
        }
        let Some(transfer) = &self.boarding else { return player.advance(world, &input, dt) };
        player.clear_pending_taps();
        let steps = player.advance(world, &crate::boarding::hold(), dt);
        if transfer.expired(player) {
            let seat = match player.mode {
                Mode::Driving(i) => Some(i),
                _ => None,
            };
            transfer.finish(player, world);
            self.left = seat.filter(|_| player.mode == Mode::OnFoot).map(|i| (i, player.character.feet()));
            self.boarding = None;
        }
        steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_right_after_getting_out_is_for_the_seat() {
        let at = DVec3::new(4.0, 1.0, -7.0);
        assert_eq!(back_in(Some((2, at)), at), Some(2));
        assert_eq!(back_in(Some((2, at)), at + DVec3::X * 0.3), Some(2));
        assert_eq!(back_in(Some((2, at)), at + DVec3::X), None, "a step away, the doors are the player's again");
        assert_eq!(back_in(None, at), None);
    }

    #[test]
    fn f_in_a_rolling_car_brakes_then_gets_out() {
        // the throttle still down from driving does not call it off; a fresh press or a second F does
        let (held, step) = leave_step(None, true, true, true, true);
        assert_eq!((held, step), (Some(true), Leave::Brake));
        let (held, step) = leave_step(held, false, true, true, true);
        assert_eq!((held, step), (Some(true), Leave::Brake));
        let (held, step) = leave_step(held, false, false, true, true);
        assert_eq!((held, step), (Some(false), Leave::Brake));
        assert_eq!(leave_step(held, false, false, false, true), (None, Leave::GetOut));
        assert_eq!(leave_step(held, false, true, true, true), (None, Leave::Stay));
        assert_eq!(leave_step(Some(true), true, true, true, true), (None, Leave::Stay));
        // at rest, or in a car with no way out drawn, F is as it was
        assert_eq!(leave_step(None, true, false, false, true), (None, Leave::Drive));
        assert_eq!(leave_step(None, true, false, true, false), (None, Leave::Drive));
    }
}
