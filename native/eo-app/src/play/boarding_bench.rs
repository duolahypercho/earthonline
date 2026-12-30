//! Repeatable play captures of a real helm transfer and a seated resident.
use super::*;
use eo_sim::output::{AgentBuffer, AgentInstance, KIND_SEDAN, VehicleBodyHint, VehicleRichState};

pub(super) fn station(args: &Args, world: &World, cw: &mut CollisionWorld, player: &mut Player, gate: bool, motor: eo_player::harbour::Motor) -> Result<(DVec3, glam::DQuat)> {
    let fleet = world.fleet.clone().context("boat_access needs a moored fleet")?;
    let i = starting_hull(world, motor).with_context(|| format!("no moored {motor:?} hull"))?;
    let mark = fleet.interiors.get(&i).and_then(|v| v.helm).context("boat_access needs --boat-interiors")?;
    let boarding = fleet.interiors[&i].boarding.clone();
    let moored = fleet.boats[i];
    let start = DVec3::new(moored.pos[0], fleet.sea_y, moored.pos[1]);
    cw.load_blocking(start, pworld::LOAD_RADIUS_M);
    cw.set_harbour(fleet, swim_bench::cpu_sea(args, world).context("boat_access needs the sea")?, 0.);
    cw.stream_harbour(start);
    cw.step_physics();
    let boat = cw.harbour.as_ref().unwrap().deck_boat(&cw.physics, i).context("missing boat")?;
    if gate {
        for mark in boarding {
            let (outward, _) = boat.hull.station_outward(mark);
            let outside = boat.point(mark + outward * 1.2).with_y(start.y - 0.4);
            player.character.stand_at(outside);
            player.fixed_step(cw, &StepInput::default());
            if matches!(player.boarding_target(cw), Some((j, eo_player::BoardingTarget::Deck(_))) if j == i) {
                let outward_yaw = outward.x.atan2(outward.z);
                return Ok((boat.point(mark) + DVec3::Y * 0.4, boat.rotation * glam::DQuat::from_rotation_y(outward_yaw)));
            }
        }
        anyhow::bail!("boat_board needs a reachable boarding gate at the starting berth");
    }
    // Put both soles on the final unobstructed stretch of the flybridge.
    player.character.stand_at(boat.point(mark + DVec3::new(0.16, 0.02, -0.20)));
    for _ in 0..12 { player.fixed_step(cw, &StepInput::default()); }
    let boat = cw.harbour.as_ref().unwrap().deck_boat(&cw.physics, i).context("missing settled boat")?;
    let local = boat.rotation.inverse() * (player.character.feet() - boat.position);
    anyhow::ensure!(matches!(player.boarding_target(cw), Some((j, eo_player::BoardingTarget::Helm(_))) if j == i),
        "walker at {local:?} must reach helm {mark:?} on boat {i}, supporting boat {:?}, grounded {}, interaction {:?}",
        player.aboard_boat(cw), player.character.grounded, player.boarding_target(cw));
    Ok((boat.point(mark) + DVec3::Y * 0.85, boat.rotation))
}

/// Same eight cars, camera and lighting for all driver-count samples.
pub(super) fn residents(start: DVec3, yaw: f64, cars: usize, occupied: usize) -> eo_sim::world::Frame {
    let mut region = AgentBuffer { origin: [start.x, start.z], ..Default::default() };
    for i in 0..cars {
        let pos = glam::DQuat::from_rotation_y(yaw) * DVec3::new((i % 2) as f64 * 3.5, 0.0, (i / 2) as f64 * 5.5);
        let car = AgentInstance { id: 47 + i as u32, pos: pos.as_vec3().to_array(), kind: KIND_SEDAN, heading: yaw as f32, ..Default::default() };
        let citizen = 3 + i as u32;
        region.vehicle_rich.push(VehicleRichState {
            vehicle_id: car.id, owner_citizen_id: citizen,
            seated_driver_citizen_id: if i < occupied { citizen } else { eo_sim::output::ID_NONE },
            driver_avatar_override: 1, body_hint: VehicleBodyHint::Sedan, ..Default::default()
        });
        region.vehicles.push(car);
    }
    eo_sim::world::Frame { regions: vec![region], ..Default::default() }
}
