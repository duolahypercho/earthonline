//! Local driver transfers use the player s fixed ticks for both the body and door.

use eo_agents::library::Library;
use eo_player::world::CollisionWorld;
use eo_player::{Mode, Player, StepInput};
#[derive(Default)]
pub struct CarAccess {
    pub boarding: Option<crate::boarding::Transfer>,
}

impl CarAccess {
    pub fn is_active(&self) -> bool {
        self.boarding.is_some()
    }

    pub fn cancel(&mut self) {
        self.boarding = None;
    }

    pub fn advance_all(&mut self, player: &mut Player, world: &mut CollisionWorld, library: Option<&Library>, visual: &crate::agents::PlayerVisual, mut input: StepInput, dt: f64) -> usize {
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
            if self.boarding.is_none() && animated
                && i.is_some() && (matches!(player.mode, Mode::Driving(i) if player.vehicles[i].forward_speed(world).abs() <= 0.5) || player.mode == Mode::OnFoot)
                && player.nearby_boat(world).is_none() {
                // Keep the door closed when its standing point or the path to it is obstructed.
                input.vehicle_toggle = false;
                player.clear_vehicle_toggle();
            }
        }
        let Some(transfer) = &self.boarding else { return player.advance(world, &input, dt) };
        player.clear_pending_taps();
        let steps = player.advance(world, &crate::boarding::hold(), dt);
        if transfer.expired(player) {
            transfer.finish(player, world);
            self.boarding = None;
        }
        steps
    }
}
