//! Server policy for cars accompanying an on-foot trip.
#[cfg(test)]
mod tests;

use super::{ParkingSources, bounds, support};
use eo_net::game::{ArrivalParking, GameWorld, arrival_using};
use eo_player::{Player, PlayerState, vehicle::Vehicle, world::{CollisionWorld, STEP_RADIUS_M}};
use eo_props::{JsProps, PropsWorld, Standards, lots, parking::{self, LegalStall}};
use eo_street::lots::StallKind;
use glam::{DQuat, DVec3};
use std::sync::Arc;

pub(crate) fn load(game: &GameWorld) -> anyhow::Result<Option<PropsWorld>> {
    let Some(street) = &game.street_plan else { return Ok(None) };
    let paths = eo_data::DataPaths::discover()?;
    let standards = Standards::load(&eo_data::CaStandards::load(&paths)?)?;
    let map = PropsWorld::new(street.clone(), Arc::new(JsProps::load()?), standards)
        .with_structures(game.decks.clone());
    parking::prepare_rules(&map)?;
    map.install_furniture(&game.city.buildings)?;
    Ok(Some(map))
}

/// Static candidates for exactly one reserved destination. The worker never
/// touches a player's physics or decides who gets a space.
pub(crate) struct BayPlan {
    center: [f64; 2],
    choices: std::sync::OnceLock<Vec<Space>>,
}

impl BayPlan {
    pub(crate) fn new([x, z, _]: [f64; 3]) -> Self {
        Self { center: [x, z], choices: Default::default() }
    }

    pub(crate) fn load(&self, map: &PropsWorld) {
        let [x, z] = self.center;
        self.choices.get_or_init(|| spaces(map, DVec3::new(x, 0., z)));
    }

    pub(crate) fn ready(&self) -> bool {
        self.choices.get().is_some()
    }

    fn at(&self, feet: DVec3) -> &[Space] {
        if self.center != [feet.x, feet.z] {
            return &[];
        }
        self.choices.get().map_or(&[], Vec::as_slice)
    }
}

struct Space {
    id: u64,
    pos: [f64; 3],
    heading: f64,
    length: f64,
    width: f64,
    kerb: Option<LegalStall>,
}

fn spaces(map: &PropsWorld, feet: DVec3) -> Vec<Space> {
    let mut choices: Vec<_> = map.legal_stalls_near([feet.x, feet.z], STEP_RADIUS_M)
        .into_iter().filter(|s| !s.static_occupied)
        .map(|s| Space {
            id: s.stall_id, pos: s.pos, heading: s.heading,
            length: s.length, width: s.width, kerb: Some(s),
        }).collect();
    if let Some(set) = map.street.lots.as_ref() {
        let lo = eo_street::tile_key(feet.x - STEP_RADIUS_M, feet.z - STEP_RADIUS_M);
        let hi = eo_street::tile_key(feet.x + STEP_RADIUS_M, feet.z + STEP_RADIUS_M);
        for tz in lo.1..=hi.1 {
            for tx in lo.0..=hi.0 {
                for lot in set.in_tile((tx, tz)) {
                    for (i, stall) in lot.layout.stalls.iter().enumerate() {
                        let [x, z] = stall.centre;
                        if stall.kind != StallKind::Regular || eo_street::tile_key(x, z) != (tx, tz)
                            || (x - feet.x).hypot(z - feet.z) > STEP_RADIUS_M
                            || lots::park(map, &lot.osm, i, stall, None, &mut None).is_some()
                        {
                            continue;
                        }
                        let Some(frame) = lots::stall_frame(stall) else { continue };
                        choices.push(Space {
                            id: lots::lot_stall_id(&lot.osm, i),
                            pos: [x, map.street.surface_at(x, z, None), z],
                            heading: frame.heading, length: frame.length, width: frame.width, kerb: None,
                        });
                    }
                }
            }
        }
    }
    let distance = |s: &Space| (s.pos[0] - feet.x).hypot(s.pos[2] - feet.z);
    choices.sort_by(|a, b| distance(a).total_cmp(&distance(b)).then(a.id.cmp(&b.id)));
    choices
}

fn place(
    sources: &ParkingSources<'_>, parking: &mut ArrivalParking, car: &Vehicle,
    cw: &CollisionWorld, feet: DVec3, candidates: &[Space],
) -> Option<(DVec3, DQuat)> {
    let spec = &car.spec;
    let radius = 0.5 * spec.length.hypot(spec.width);
    for space in candidates {
        let [x, plan_y, z] = space.pos;
        if space.length < spec.length || space.width < spec.width
            || (x - feet.x).hypot(z - feet.z) + radius > STEP_RADIUS_M
        {
            continue;
        }
        let datum = match &space.kerb {
            Some(stall) => {
                let Some((datum, _)) = support(cw, spec, feet, stall) else { continue };
                datum
            }
            None => {
                let y = cw.surface_beside(feet, x, z);
                if !y.is_finite() || !plan_y.is_finite() || (y - plan_y).abs() > spec.design_gap() {
                    continue;
                }
                DVec3::new(x, y, z)
            }
        };
        // Check the actual configured car against the colliders as well as
        // Play's projected footprint against cars and paint in the street plan.
        let Some(pose) = car.parking_pose(cw, datum, space.heading) else { continue };
        let Some(mut body) = bounds(datum, pose.1, spec.length, spec.width, spec.height) else { continue };
        body.area.stall_id = Some(space.id);
        let entry = space.kerb.as_ref().map(|s| s.entry);
        if sources.clear_for(&body, space.pos, entry, feet, spec.height)
            && parking.reserve_car(x, z, radius)
        {
            return Some(pose);
        }
    }
    None
}

/// On an initial on-foot join there is no previous car pose to keep.
/// Preserve a safe starting position. For a blocked one prefer an actual
/// space, then fit the starter near the player on supported ground. Travel
/// must never use the latter fallback, even if every marked bay is full.
pub(crate) fn starter(
    map: Option<&PropsWorld>, player: &mut Player, cw: &mut CollisionWorld,
    spawns: &mut [[f32; 3]], parking: &mut ArrivalParking,
) {
    let ([car], [spawn]) = (&mut player.vehicles[..], spawns) else { return };
    let feet = player.character.feet();
    let yaw = player.yaw;
    parking.keep_walk_clear(feet.x, feet.z);
    let sources = map.and_then(ParkingSources::online);
    let spec = &car.spec;
    // A fallback starter can fit the ground and still block the player's
    // first steps. Sweep the walking capsule one car length ahead before
    // reserving that pose. Marked parking keeps its own access checks.
    let diameter = 2. * eo_player::tuning::capsule::RADIUS_M;
    let forward = [feet.x + yaw.sin() * spec.length * 0.5, feet.z + yaw.cos() * spec.length * 0.5];
    let clear = |at: DVec3, rot: DQuat| {
        let Some(body) = bounds(at, rot, spec.length, spec.width, spec.height) else { return false };
        !body.area.intersects(forward, yaw, spec.length + diameter, diameter)
            && sources.as_ref().is_none_or(|s| s.clear_for(&body, at.to_array(), None, feet, spec.height))
    };
    let at = car.datum(cw);
    if car.parking_pose(cw, at, yaw).is_some()
        && clear(at, car.pose(cw).1)
        && parking.reserve_car(at.x, at.z, 0.5 * spec.length.hypot(spec.width))
    {
        return;
    }
    let pose = sources.as_ref().and_then(|s| place(s, parking, car, cw, feet, &spaces(s.map, feet)))
        .or_else(|| parking.nearby_pose(car, cw, feet, yaw, 0, clear));
    if let Some((centre, rotation)) = pose {
        let mut state = car.state(cw);
        state.translation = centre.as_vec3().to_array();
        state.rotation = rotation.as_quat().to_array();
        state.handbrake = true;
        car.set_state(cw, &state);
        let at = car.datum(cw);
        *spawn = [at.x as f32, at.z as f32, car.yaw(cw) as f32];
    }
}

pub(crate) fn land(
    prepared: Option<(&PropsWorld, &BayPlan)>, player: &Player, cw: &mut CollisionWorld,
    at: [f64; 3], parking: &mut ArrivalParking,
) -> PlayerState {
    parking.keep_walk_clear(at[0], at[1]);
    let sources = prepared.and_then(|(map, plan)| Some((ParkingSources::online(map)?, plan)));
    arrival_using(player, cw, at, |_, car, world, feet| {
        // Recheck the road, every wheel, nearby bodies and current reservations
        // at landing. A worker only supplied the list of possible stalls.
        let pose = sources.as_ref().and_then(|(s, plan)| place(s, parking, car, world, feet, plan.at(feet)));
        // Reuse the normal stop and handbrake logic at the departure pose
        // when the destination is full or has no verified street plan.
        Some(pose.unwrap_or_else(|| car.pose(world)))
    })
}
