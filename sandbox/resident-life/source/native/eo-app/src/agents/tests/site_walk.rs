//! An isolated continuation of the selected sidewalk pilot. The two runs
//! start from the same measured public pavement, not from a home departure.
//! Only the initial condition is supplied. LifeSim owns every subsequent step.
use super::site_resident;
use crate::kit_doors::spatial_replay as door;
mod rich;
mod rest;
use anyhow::{Context, Result, ensure};
use eo_sim::{
    LifeSim, Network,
    life::{Citizen, CitizenLeg, WalkPurpose, spatial_visit::SEARCH_BUDGET},
    property::{Action, Actor, Address},
    spatial::{
        Change, Destination, Navigator, Phase,
        door::Closer,
        ground::Kind,
        mesh::Point,
        recorded::{Map, Parameters, Station},
    },
    vehicles::Fleet,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    f64::consts::FRAC_PI_2,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

const DT: f64 = 1. / 60.;
const ID: u32 = 8;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pilot {
    building: String,
    place: u32,
    id: u32,
    start: Point,
    yaw: f64,
    action: String,
    landing: Point,
    face: Point,
    station: Address,
    radius: f64,
    standing: f64,
    step: f64,
    extent: [f64; 4],
    hold_open: bool,
    #[serde(default)]
    auto_close: bool,
    limit: usize,
    #[serde(default)]
    budget: Option<usize>,
}

#[derive(Deserialize)]
struct Chair {
    at: Address,
    standing_mark: Point,
    pan: Point,
    slot: u32,
}

#[derive(Deserialize)]
struct Binding {
    status: String,
    building: String,
    cafe_tenant: u32,
    owner: Actor,
    granted: Address,
    reachable: Vec<Chair>,
    service: Service,
}

#[derive(Deserialize)]
struct Service {
    venue: u32,
    registered: usize,
    price_cents: u32,
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let meta = fs::symlink_metadata(path)?;
    ensure!(
        meta.is_file() && meta.len() <= 1024 * 1024,
        "invalid pilot input"
    );
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn same_point(a: Point, b: Point) -> bool {
    a.into_iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-8)
}

fn prepare(dir: &Path, life: &LifeSim, p: &Pilot) -> Result<(Map, Destination, u32, Binding)> {
    ensure!(
        p.id == ID
            && p.action == "Sit"
            && p.yaw.is_finite()
            && !(p.hold_open && p.auto_close)
            && p.start.iter().all(|x| x.is_finite())
            && (1..=10_000).contains(&p.limit)
            && p.budget.unwrap_or(SEARCH_BUDGET) == SEARCH_BUDGET,
        "invalid or incompatible pilot"
    );
    let c = life
        .citizens
        .get(ID as usize)
        .context("missing original resident")?;
    let actor = Actor {
        resident: c.id,
        household: c.profile.household_id,
    };
    let resident: Value = read(&dir.join("resident.json"))?;
    ensure!(
        life.seed == 4524
            && c.id == ID
            && c.walker_id == 1073741832
            && actor.household == 7
            && c.home_place == 45738
            && c.work_place == 14460
            && c.active_block == 0
            && !c.materialized
            && c.speed == 0.
            && resident["id"] == c.id
            && resident["walker"] == c.walker_id
            && resident["household"] == actor.household
            && resident["seed"] == life.seed
            && resident["home"] == c.home_place
            && resident["work"] == c.work_place
            && resident["gait"]
                .as_f64()
                .is_some_and(|v| (v - c.gait).abs() < 1e-12)
            && matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. }
            if place_id == c.home_place),
        "changed original population or starting block"
    );
    let schedule = resident["schedule"]
        .as_array()
        .context("missing original schedule")?;
    ensure!(
        schedule.len() == c.schedule.len()
            && schedule.iter().zip(&c.schedule).all(|(row, b)| {
                row["place"] == b.place_id
                    && row["kind"] == format!("{:?}", b.place_kind)
                    && row["hour"]
                        .as_f64()
                        .is_some_and(|h| (h - b.start_hour).abs() < 1e-12)
                    && row["cashier"] == b.is_cashier_shift
                    && row["dog"] == b.is_dog_walk
            }),
        "changed original schedule"
    );
    let site = life
        .observed_property(p.place)
        .context("missing live property")?;
    let registry = life.property_registry().context("missing property scope")?;
    let b: Binding = read(&dir.join("binding.json"))?;
    ensure!(
        b.status == "verified"
            && b.owner == actor
            && b.cafe_tenant == p.place
            && b.building == p.building
            && site.at.building == p.building
            && b.granted == p.station
            && b.service.venue == site.venue
            && b.service.registered != 0
            && b.service.price_cents > 0
            && registry.scope().map == "sf"
            && registry.scope().world == 0
            && registry.scope().seed == life.seed
            && registry.known(ID) == Some(actor)
            && registry.allows(actor, &p.station, Action::Sit),
        "different property or owner"
    );
    let index = b
        .reachable
        .iter()
        .position(|x| x.at == p.station)
        .context("missing standing mark")?;
    let chair = &b.reachable[index];
    let room = life.venues.get(site.venue).context("missing bound room")?;
    let mark = room
        .chair_aisle(chair.slot)
        .context("missing measured standing mark")?
        .0;
    let pan = room
        .measured_pan(chair.slot)
        .context("missing measured cushion")?
        .1;
    ensure!(
        same_point(p.landing, chair.standing_mark)
            && same_point(p.face, chair.pan)
            && same_point(mark, p.landing)
            && same_point(pan, p.face)
            && site
                .slots
                .iter()
                .any(|x| x.slot == chair.slot && x.at == chair.at)
            && life.property_station(c, p.place, site.venue, chair.slot),
        "different live chair or approach"
    );
    // The JSON reader can round a coordinate by one ULP. Retain binding
    // order, but pin the authoritative, freshly observed coordinates.
    let pins = b
        .reachable
        .iter()
        .map(|x| {
            let point = room
                .chair_aisle(x.slot)
                .context("missing reachable chair")?
                .0;
            ensure!(same_point(x.standing_mark, point), "stale approach pin");
            Ok(point)
        })
        .collect::<Result<Vec<_>>>()?;
    let map = Map::load(
        dir,
        registry,
        site.revision,
        &pins,
        Parameters {
            radius: p.radius,
            standing: p.standing,
            step: p.step,
            extent: p.extent,
        },
    )?;
    ensure!(map.place == p.place, "wrong surveyed tenant");
    let dest = map.destination(
        registry,
        &Station {
            address: p.station.clone(),
            stand: mark,
            face: pan,
        },
        index,
        Action::Sit,
    )?;
    let mesh = &map.survey.mesh;
    let start = mesh
        .nearest(p.start, 1e-6, |i| mesh.zone(i) == 0)
        .context("start is not a surveyed exterior node")?;
    let [x, y, z] = mesh.point(start);
    let support = map
        .ground
        .on_foot(x, z, p.radius)
        .context("missing starting support")?;
    ensure!(
        support.zone == 0
            && matches!(support.kind, Kind::Sidewalk | Kind::Ramp)
            && (support.y - y).abs() <= 0.012
            && map
                .survey
                .solids
                .clear([x, y, z], [x, y, z], p.radius + 0.03, p.standing),
        "unsupported or obstructed starting pavement"
    );
    Ok((map, dest, start, b))
}

/// Establish an independent partial trial. Never turn a previously walked
/// position into another origin within a trace. Keep the original body,
/// schedule and generated gait intact at this measured start.
fn begin(
    life: &mut LifeSim,
    original: &Citizen,
    map: &Map,
    dest: &Destination,
    start: u32,
    yaw: f64,
) -> Result<()> {
    ensure!(
        life.spatial_visit(ID).is_none(),
        "previous controller remains attached"
    );
    let [x, y, z] = map.survey.mesh.point(start);
    let door = life
        .places
        .get(map.place)
        .context("missing walking destination")?
        .door
        .pos;
    let mut c = original.clone();
    c.pos = [x, z];
    c.y = y;
    c.yaw = yaw;
    c.leg = CitizenLeg::Walking {
        goal: door,
        purpose: WalkPurpose::ToPlace(map.place),
        route: None,
        step_idx: 0,
        footway: eo_sim::network::NONE,
        arc: 0.,
        dir: 1,
        kerb_wait: None,
        crossing_leg: None,
    };
    life.citizens[ID as usize] = c;
    ensure!(life.follow_citizen(Some(ID)), "missing resident walker");
    life.start_spatial_walk(ID, map.place, map.survey.clone(), dest.clone(), start)
}

fn present(life: &mut LifeSim, map: &Map, venue: u32, radians: f64) -> Result<()> {
    ensure!((0. ..=FRAC_PI_2).contains(&radians), "invalid door angle");
    let leaf = map.door.sample(radians, false, false);
    let request = life.interactions.present_door(venue, Some(leaf));
    let loaded = life
        .interactions
        .door_leaf(venue)
        .context("missing live leaf")?;
    ensure!(
        request.actor.is_none()
            && !request.open
            && !loaded.locked
            && map
                .door
                .observed_angle(loaded)
                .is_some_and(|a| (a - radians).abs() < 1e-6),
        "unverified or held door"
    );
    Ok(())
}

fn walk(
    life: &mut LifeSim,
    map: &Map,
    p: &Pilot,
    primary: bool,
    start: u32,
    target: &Destination,
) -> Result<Value> {
    let venue = life
        .observed_property(p.place)
        .context("lost property")?
        .venue;
    let mut frames = Vec::with_capacity(p.limit);
    let initial = life.spatial_visit(ID).context("missing visit")?;
    let mut previous = initial.pose.pos;
    let nearby = life
        .citizens
        .iter()
        .filter(|c| {
            c.id != ID
                && c.materialized
                && !matches!(
                    c.leg,
                    CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. }
                )
                && (c.pos[0] - map.door.centre[0]).hypot(c.pos[1] - map.door.centre[2]) <= 65.
        })
        .map(|c| {
            json!({"id":c.id, "walker":c.walker_id, "pos":c.pos,
            "speed":c.speed, "yaw":c.yaw})
        })
        .collect::<Vec<_>>();
    // If another real body is present, compare against the same navigator
    // with geometry alone. The reference has no control of the citizen.
    let mut reference = if nearby.is_empty() {
        None
    } else {
        Some(Navigator::begin(
            map.survey.clone(),
            life.property_registry().context("missing pilot registry")?,
            initial.actor,
            target.clone(),
            start,
            initial.pose,
        )?)
    };
    let mut divergence = Value::Null;
    let mut travel = 0.;
    let mut entered = None;
    let mut arrived = None;
    let mut located = None;
    let mut max_step = 0_f64;
    let auto_close = primary && p.auto_close;
    let hold_open = primary && p.hold_open;
    let mut closer = Closer::opened();
    for tick in 0..p.limit {
        let radians = if auto_close {
            closer.step(map.door, previous, p.radius, p.standing, DT)?
        } else if hold_open {
            FRAC_PI_2
        } else {
            0.
        };
        present(life, map, venue, radians)?;
        let phase = life.advance_spatial_walk(ID, DT, |_, b, radius| {
            map.ground
                .on_foot(b[0], b[2], radius)
                .is_some_and(|g| (g.y - b[1]).abs() <= 0.02)
        })?;
        let state = life
            .spatial_visit(ID)
            .context("missing visit after advance")?;
        let c = &life.citizens[ID as usize];
        let pose = state.pose;
        if let Some(nav) = &mut reference
            && divergence.is_null()
        {
            nav.set_door_sample(life.interactions.door_leaf(venue));
            let unopposed = nav.tick(
                life.property_registry().context("missing pilot registry")?,
                state.revision,
                DT,
                c.cruise_speed,
                SEARCH_BUDGET,
                |_, b, radius| {
                    map.ground
                        .on_foot(b[0], b[2], radius)
                        .is_some_and(|g| (g.y - b[1]).abs() <= 0.02)
                },
            )?;
            if unopposed.pos != pose.pos
                || unopposed.speed != pose.speed
                || nav.phase() != phase
                || nav.events() != state.events
            {
                divergence = json!({"tick":tick, "single_pos":unopposed.pos, "live_pos":pose.pos,
                    "single_speed":unopposed.speed, "live_speed":pose.speed,
                    "single_phase":format!("{:?}",nav.phase()), "live_phase":format!("{phase:?}")});
            }
        }
        let step = (pose.pos[0] - previous[0]).hypot(pose.pos[2] - previous[2]);
        ensure!(
            state.actor.resident == ID
                && state.actor.household == 7
                && state.walker == c.walker_id
                && state.place == p.place
                && state.ticks == tick as u64 + 1
                && state.cancelled.is_none()
                && state.target == &p.station
                && state.phase == phase
                && [c.pos[0], c.y, c.pos[1]] == pose.pos
                && c.gait == pose.gait
                && c.yaw == pose.yaw
                && c.speed == pose.speed
                && step <= 0.08
                && map
                    .survey
                    .solids
                    .clear(previous, pose.pos, p.radius, p.standing),
            "changed actor, motion or static obstruction at tick {tick}"
        );
        let support = map
            .ground
            .sample(pose.pos[0], pose.pos[2])
            .context("lost measured floor")?;
        ensure!(
            (support.y - pose.pos[1]).abs() <= 0.02,
            "height discrepancy at tick {tick}"
        );
        ensure!(
            auto_close || hold_open || (state.zone == 0 && support.zone == 0 && phase != Phase::Arrived),
            "closed door admitted the walker at tick {tick}"
        );
        let observed = state
            .door_radians
            .context("missing navigator leaf observation")?;
        ensure!(
            (observed - radians).abs() < 1e-6,
            "door changed at tick {tick}"
        );
        for event in state.events {
            match *event {
                Change::Located(id) => {
                    ensure!(
                        id == map.door.id && state.visible.iter().any(|c| c.id == id),
                        "entrance recognized without observation"
                    );
                    located = Some(tick);
                }
                Change::Enter(_) => {
                    entered = Some(tick);
                }
                Change::Arrived => {
                    arrived = Some(tick);
                }
                _ => {}
            }
        }
        let events = state
            .events
            .iter()
            .map(|e| format!("{e:?}"))
            .collect::<Vec<_>>();
        let attention = state.attention;
        frames.push(json!({
            "tick":tick, "pos":pose.pos, "speed":pose.speed, "yaw":pose.yaw, "gait":pose.gait,
            "zone":state.zone, "phase":format!("{phase:?}"), "events":events, "changes":events,
            "located":state.located, "door_radians":observed,
            "attention":attention.map(|a| a.cue.at), "attention_id":attention.map(|a| a.cue.id),
            "weight":attention.map_or(0., |a| a.weight),
            "attention_kind":attention.map(|a| format!("{:?}",a.cue.kind)),
            "reason":attention.map(|a| format!("{:?}",a.reason)),
            "visible":state.visible.iter().map(|c| c.id).collect::<Vec<_>>(),
        }));
        travel += step;
        max_step = max_step.max(step);
        previous = pose.pos;
        if matches!(phase, Phase::Arrived | Phase::Denied | Phase::Unreachable) {
            break;
        }
    }
    let end = life.spatial_visit(ID).context("missing terminal visit")?;
    Ok(json!({
        "frames":frames, "phase":format!("{:?}",end.phase), "zone":end.zone,
        "located":located, "entered":entered, "arrived":arrived, "travel_m":travel,
        "max_step_m":max_step, "end":end.pose.pos, "room":end.room,
        "hold_open":hold_open, "auto_close":auto_close, "ticks":frames.len(),
        "nearby_residents":nearby, "first_single_walker_difference":divergence,
    }))
}

/// A fixed-step owner must retain the exact arrived pose even when the
/// ordinary movement and grounding loops run. Do not request or claim a seat.
fn hold(life: &mut LifeSim, net: &Network, map: &Map, ticks: usize) -> Result<()> {
    let state = life.spatial_visit(ID).context("missing arrived resident")?;
    let expected = state.pose;
    let venue = state.venue;
    let radians = state.door_radians.context("missing final door angle")?;
    let fleet = Fleet::default();
    for i in 0..2 {
        let time = (ticks + i) as f64 * DT;
        present(life, map, venue, radians)?;
        life.step_with_world(
            net,
            &fleet,
            [expected.pos[0], expected.pos[2]],
            site_resident::START_HOUR + time / 3600.,
            time,
            DT,
            &[],
            &[],
            None,
        );
        let state = life
            .spatial_visit(ID)
            .context("lost resident on ordinary step")?;
        let c = &life.citizens[ID as usize];
        ensure!(
            state.phase == Phase::Arrived
                && state.events.is_empty()
                && [c.pos[0], c.y, c.pos[1]] == expected.pos
                && c.yaw == expected.yaw
                && c.speed == 0.
                && c.gait == expected.gait
                && life.table_meal(ID).is_none(),
            "ordinary simulation replaced the arrived pose"
        );
    }
    Ok(())
}

pub(super) fn check(dir: &Path, life: &mut LifeSim, net: &Network, entry: &eo_render::enterable::KitEntry) -> Result<()> {
    let Some(input) = std::env::var_os("EO_SPATIAL_WALK") else {
        return Ok(());
    };
    let input = PathBuf::from(input);
    ensure!(
        input.is_absolute(),
        "EO_SPATIAL_WALK requires an absolute pilot path"
    );
    let p: Pilot = read(&input)?;
    let (map, dest, start, binding) = prepare(dir, life, &p)?;
    if let Some(rest) = std::env::var_os("EO_SPATIAL_REST") {
        let input = PathBuf::from(rest);
        ensure!(input.is_absolute(), "EO_SPATIAL_REST requires a local absolute path");
        return rest::run(dir, life, net, &p, &map, &dest, start, &binding, &input, entry);
    }
    let original = life.citizens[ID as usize].clone();
    let mut closed = Value::Null;
    if p.hold_open || p.auto_close {
        begin(life, &original, &map, &dest, start, p.yaw)?;
        closed = walk(life, &map, &p, false, start, &dest)?;
        life.cancel_spatial_walk(ID);
        ensure!(
            life.release_spatial_walk(ID),
            "closed control did not stop outside"
        );
    }
    begin(life, &original, &map, &dest, start, p.yaw)?;
    let mut trial = walk(life, &map, &p, true, start, &dest)?;
    let frames = trial["frames"].take();
    let mut report = json!({
        "fps":60, "seed":life.seed, "id":ID, "walker":original.walker_id,
        "household":original.profile.household_id, "building":p.building, "place":p.place,
        "station":p.station, "landing":map.survey.mesh.point(dest.landing), "face":dest.face,
        "start":map.survey.mesh.point(start),
        "initial_gait":original.gait, "radius":p.radius, "standing":p.standing,
        "step":p.step, "extent":p.extent, "budget":SEARCH_BUDGET, "frames":frames, "stats":trial,
        "closed":closed, "labels":map.labels, "scope":map.survey.scope,
        "revision":map.survey.revision, "price_cents":binding.service.price_cents,
        "title":if p.auto_close {"Café approach with an automatic door closer"} else if p.hold_open {
            "Café approach with the door held open"
        } else {"Closed café door control"},
        "provenance":"Isolated public pavement approach. No home departure or hand claim.",
        "handoff":"The furthest permitted action is standing at the measured chair approach. Sitting, payment, eating and the return trip are outside this trial.",
        "door_control":if p.auto_close {"initially open, automatic closer"} else if p.hold_open {
            "manually held open"
        } else {"closed"},
        "auto_close":p.auto_close, "hold_open":p.hold_open,
        "native_hold_ticks":0,
    });
    let result = (|| -> Result<()> {
        if p.hold_open || p.auto_close {
            let state = life.spatial_visit(ID).context("missing arrival")?;
            ensure!(
                report["closed"]["located"].is_number()
                    && report["closed"]["entered"].is_null()
                    && report["closed"]["zone"] == 0
                    && report["closed"]["arrived"].is_null(),
                "closed control must see the entrance and remain outside"
            );
            ensure!(
                state.phase == Phase::Arrived
                    && state.pose.pos == map.survey.mesh.point(dest.landing)
                    && state
                        .room
                        .is_some_and(|r| r.building == p.building && r.room == p.station.room)
                    && report["stats"]["arrived"].is_number()
                    && report["stats"]["entered"].is_number(),
                "expected a witnessed entrance and an exact arrival"
            );
            if p.auto_close {
                let frames = report["frames"].as_array().context("missing automatic door frames")?;
                ensure!(
                    frames.first().and_then(|v| v["door_radians"].as_f64())
                        .is_some_and(|a| (a - FRAC_PI_2).abs() < 1e-6)
                        && frames.iter().any(|v| v["door_radians"].as_f64()
                            .is_some_and(|a| a < FRAC_PI_2 - 1e-6)),
                    "automatic closer did not move after the open start"
                );
            }
            hold(life, net, &map, report["frames"].as_array().unwrap().len())?;
            report["native_hold_ticks"] = json!(2);
        }
        let c = &life.citizens[ID as usize];
        ensure!(
            c.profile == original.profile
                && c.schedule == original.schedule
                && c.work_place == original.work_place
                && c.home_place == original.home_place
                && life.table_meal(ID).is_none(),
            "changed resident or unsolicited service"
        );
        Ok(())
    })();
    if let Err(err) = &result {
        report["error"] = json!(format!("{err:#}"));
    }
    let mut out = BufWriter::new(File::create_new(dir.join("live-walk.json"))?);
    serde_json::to_writer(&mut out, &report)?;
    out.flush()?;
    result
}
