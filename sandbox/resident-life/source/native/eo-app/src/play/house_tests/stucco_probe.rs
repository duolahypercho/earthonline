//! Isolated controller evidence for two interior portals in the installed
//! 37th Avenue plan. No resident or home assignment is involved.
use crate::{
    house_furnishings::{DynamicInteriorDoor, StuccoHouseDynamic},
    house_interact::{HouseInteraction, InteractTarget},
    house_items::HouseItems,
};
use anyhow::{Context, Result, ensure};
use eo_assets::placement::PlacementConstants;
use eo_data::{City, DataPaths, ElevationGrid, groundscale, places::PlaceIndex};
use eo_kit::house_plans::{Door, Room};
use eo_player::{
    Player,
    character::Character,
    street_ground::StreetGround,
    tuning::{FIXED_STEP_S, capsule},
    world::{BuildingSet, CollisionWorld, layer},
};
use eo_render::{
    authored::MaterialTable,
    enterable::{KitEntry, PlanPose},
};
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use glam::{DQuat, DVec2, DVec3};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::PathBuf, sync::Arc};

const HOME: &str = "walk-in-stucco-home";
const LEVEL: usize = 1;
const ROOMS: [&str; 2] = ["kitchen", "bedroom"];

struct Asked(Option<String>);
impl Drop for Asked {
    fn drop(&mut self) {
        eo_kit::house_plans::set_asked_plan(self.0.as_deref());
    }
}

fn find_entry(
    kc: &eo_kit::city::KitCity,
    street: &StreetWorld,
    center: [f64; 2],
) -> Result<KitEntry> {
    let mut candidates = Vec::new();
    for (b, record) in kc.records.iter().enumerate() {
        if kc.excluded.contains(&b)
            || record.polygon.is_empty()
            || !record
                .polygon
                .iter()
                .all(|p| (p.x - center[0]).abs() < 120. && (p.z - center[1]).abs() < 120.)
        {
            continue;
        }
        let distance = record
            .polygon
            .iter()
            .map(|p| (p.x - center[0]).hypot(p.z - center[1]))
            .fold(f64::INFINITY, f64::min);
        candidates.push((distance, b));
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (_, b) in candidates {
        let Some(entry) = eo_render::enterable::kit_entry(kc, street, b as u32) else {
            continue;
        };
        let interior = &entry.interior;
        if interior.template == Some(HOME)
            && interior.plan_pose.is_some()
            && ROOMS.iter().all(|&room| {
                interior
                    .interactive_doors
                    .iter()
                    .any(|d| d.storey == LEVEL && d.from == "hall" && d.to == room)
            })
        {
            return Ok(entry);
        }
    }
    anyhow::bail!("no fitted {HOME} with both interactive leaves in the 37th Avenue search window")
}

fn doors(entry: &KitEntry) -> HouseInteraction {
    // Same installed leaf geometry as house_furnishings, without GPU spans.
    let interior_doors = entry
        .interior
        .interactive_doors
        .iter()
        .map(|d| DynamicInteriorDoor {
            id: d.id.clone(),
            label: d.id.clone(),
            storey: d.storey,
            from: d.from.clone(),
            to: d.to.clone(),
            hinge: d.hinge,
            closed_centre: d.closed_centre,
            half: d.half,
            closed_yaw: d.closed_yaw,
            swing_rad: d.swing_rad,
            handle_world: d.handle_world,
            along_s: d.along_s,
            width: d.width,
            spans: Vec::new(),
        })
        .collect();
    HouseInteraction::new(StuccoHouseDynamic {
        building: entry.building,
        interior_doors,
        ..Default::default()
    })
}

fn inside(room: &Room, p: [f64; 3]) -> bool {
    room.all_rects()
        .any(|[x0, y0, x1, y1]| (x0..=x1).contains(&p[0]) && (y0..=y1).contains(&p[1]))
}

fn floor(cw: &CollisionWorld, p: DVec3) -> Option<DVec3> {
    let hit = cw.raycast(p + DVec3::Y * 0.05, DVec3::NEG_Y, 0.12, layer::STREET, None)?;
    (hit.normal.y > 0.5 && (hit.point.y - p.y).abs() <= 0.05).then_some(hit.point)
}

fn clear(cw: &CollisionWorld, feet: DVec3) -> bool {
    let base = feet + DVec3::Y * (capsule::RADIUS_M + capsule::CONTROLLER_OFFSET_M + 0.003);
    cw.sphere_cast(
        base,
        DVec3::Y,
        2. * capsule::HALF_HEIGHT_M,
        capsule::RADIUS_M,
        Character::filter(),
        None,
    )
    .is_none()
}

fn stance(cw: &CollisionWorld, pose: &PlanPose, room: &Room, xy: [f64; 2]) -> Option<DVec3> {
    let surface = floor(
        cw,
        DVec3::from_array(pose.to_world(LEVEL, [xy[0], xy[1], 0.0])),
    )?;
    let mut actor = Character::new(surface + DVec3::Y * 0.035);
    for _ in 0..14 {
        actor.step(cw, 0., 0., true);
        if actor.grounded {
            break;
        }
    }
    let feet = actor.feet();
    (actor.grounded
        && feet.distance(surface) < 0.045
        && clear(cw, feet)
        && inside(room, pose.to_plan(LEVEL, feet.to_array())))
    .then_some(feet)
}

// Identical target sequence in both controls. No jumps, teleport or retry
// from an advanced position. Keep the first collision and all measured feet.
fn walk(
    cw: &CollisionWorld,
    pose: &PlanPose,
    door: &Door,
    room: &Room,
    start: DVec3,
    goals: &[DVec3],
) -> (bool, Value) {
    let mut actor = Character::new(start);
    actor.grounded = true;
    let mut frames = Vec::new();
    let mut failure = None;
    let mut crossed = false;
    let mut peak_step: f64 = 0.;
    let mut peak_rise: f64 = 0.;
    let mut distance = 0.;
    for (leg, &goal) in goals.iter().enumerate() {
        let mut stalled = 0;
        for _ in 0..180 {
            let before = actor.feet();
            if before.distance(goal) < 0.035 {
                break;
            }
            let delta = DVec2::new(goal.x - before.x, goal.z - before.z).clamp_length_max(0.025);
            let movement = actor.step(cw, delta.x, delta.y, true);
            let feet = actor.feet();
            let local = pose.to_plan(LEVEL, feet.to_array());
            let step = feet.distance(before);
            let supported = floor(cw, feet).is_some();
            let free = clear(cw, feet);
            peak_step = peak_step.max(step);
            peak_rise = peak_rise.max((feet.y - before.y).abs());
            distance += step;
            crossed |= local[1] > door.at[1] && (local[0] - door.at[0]).abs() < door.width_m / 2.;
            frames.push(json!({"leg":leg,"feet":feet.to_array(),"local":local,
                "grounded":actor.grounded,"supported":supported,"clear":free,
                "limited":movement.building_limited,"step_m":step}));
            if !feet.is_finite()
                || step > 0.06
                || movement.building_limited
                || !actor.grounded
                || !supported
                || !free
            {
                failure = Some("unsafe_sample");
                break;
            }
            stalled = if step < 0.001 { stalled + 1 } else { 0 };
            if stalled >= 5 {
                failure = Some("blocked");
                break;
            }
        }
        if failure.is_none() && actor.feet().distance(goal) >= 0.035 {
            failure = Some("timeout");
        }
        if failure.is_some() {
            break;
        }
    }
    let end = actor.feet();
    let arrived = inside(room, pose.to_plan(LEVEL, end.to_array())) && crossed && failure.is_none();
    (
        arrived,
        json!({"start":start.to_array(),"goals":goals.iter().map(|p|p.to_array()).collect::<Vec<_>>(),
        "end":end.to_array(),"arrived":arrived,"crossed":crossed,"failure":failure,
        "distance_m":distance,"peak_step_m":peak_step,"peak_rise_m":peak_rise,"frames":frames}),
    )
}

fn trial(
    cw: &mut CollisionWorld,
    hi: &mut HouseInteraction,
    entry: &KitEntry,
    pose: &PlanPose,
    hall: &Room,
    room: &Room,
    door: &Door,
    start: DVec3,
) -> Result<Value> {
    ensure!(
        door.axis == "y" && door.from == hall.id && door.to == room.id,
        "unsupported entry {}",
        door.id
    );
    let idx = entry
        .interior
        .interactive_doors
        .iter()
        .position(|d| d.storey == LEVEL && d.id == format!("L{LEVEL}_{}", door.id))
        .context("no installed door")?;
    let leaf = &entry.interior.interactive_doors[idx];
    let [x, y] = door.at;
    let approach =
        stance(cw, pose, hall, [x, y - 0.60]).context("no clear approach on hall side")?;
    let goal = [0.55, 0.45, 0.65, 0.75]
        .into_iter()
        .find_map(|offset| stance(cw, pose, room, [x, y + offset]))
        .context("no supported room-side marker")?;
    let goals = [approach, goal];
    let ray = |cw: &CollisionWorld| {
        cw.raycast(
            approach + DVec3::Y,
            (goal - approach).normalize(),
            goal.distance(approach),
            layer::WORLD,
            None,
        )
        .map(|hit| hit.point.to_array())
    };
    let closed_hit = ray(cw);
    let (closed_ok, closed) = walk(cw, pose, door, room, start, &goals);
    let mut report = json!({"door":door.id,"room":room.id,"closed":closed});
    let closed_blocked = closed_hit.is_some()
        && !closed_ok
        && report["closed"]["crossed"] == false
        && report["closed"]["failure"] == "blocked";
    report["closed_ray_hit"] = json!(closed_hit);
    report["closed_direct_no_path"] = json!(closed_blocked);
    let handle = DVec3::from_array(leaf.handle_world);
    let aim = approach + DVec3::Y * 1.1;
    let reach = (handle - aim).length();
    let mut player = Player::new(approach, 0.);
    ensure!(reach < 1.25, "handle out of reach");
    let eye = approach + DVec3::Y * 1.5;
    let (target, _) = hi
        .hovered_target(eye, handle - eye, approach, true)
        .context("could not pick fitted handle from the hall")?;
    ensure!(
        target == InteractTarget::InteriorDoor(idx),
        "picked a different object"
    );
    ensure!(
        hi.trigger(target, &mut player, None, cw),
        "door trigger failed"
    );
    let mut sweep = Vec::new();
    for tick in 1..=120 {
        hi.step(FIXED_STEP_S, &mut player, false, None, cw);
        cw.physics.step();
        let pos = player.position(cw);
        sweep.push(
            json!({"tick":tick,"feet":pos.to_array(),"clear":clear(cw,pos),"ray_hit":ray(cw),
            "give_way_mps":player.give_way.to_array()}),
        );
    }
    let swing_clear = sweep
        .iter()
        .all(|s| s["clear"] == true && s["give_way_mps"] == json!([0., 0., 0.]));
    let open_hit = ray(cw);
    report["open_ray_hit"] = json!(open_hit);
    let (open_ok, open) = walk(cw, pose, door, room, start, &goals);
    let (return_ok, back) = if open_ok {
        let end = serde_json::from_value::<[f64; 3]>(open["end"].clone())?;
        walk(
            cw,
            pose,
            door,
            hall,
            DVec3::from_array(end),
            &[approach, start],
        )
    } else {
        (false, Value::Null)
    };
    report["open"] = open;
    report["return"] = back;
    report["sweep"] = json!(sweep);
    report["reach_m"] = json!(reach);
    report["pass"] =
        json!(closed_blocked && open_hit.is_none() && swing_clear && open_ok && return_ok);
    Ok(report)
}

#[test]
#[ignore = "requires the installed SF city and a fresh absolute EO_STUCCO_SCAN directory"]
fn installed_stucco_room_probe() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("EO_STUCCO_SCAN").context("set EO_STUCCO_SCAN")?);
    ensure!(
        dir.is_absolute() && !dir.try_exists()?,
        "use a fresh absolute EO_STUCCO_SCAN"
    );
    fs::create_dir_all(&dir)?;
    let _world = super::world_lock();
    let _flags = crate::house_furnishings::house_plan_guard();
    let _asked = Asked(eo_kit::house_plans::asked_plan());
    eo_kit::archetypes::stucco_row::set_variety(false);
    eo_kit::archetypes::stucco_row::set_storey_heights(true);
    eo_kit::elevation::set_real_doors(true);
    eo_street::grounding::set_front_walk_floor(true);
    eo_street::grounding::set_front_yards(true);
    eo_kit::pipeline::set_row_front_floor(true);
    eo_render::enterable::set_house_plans(true);
    eo_render::enterable::set_house_interior_detail(true);
    eo_kit::house_plans::set_doelger_blueprint(true);
    eo_render::kit::set_enterable_houses(true);
    eo_kit::house_plans::set_asked_plan(Some(HOME));
    let paths = DataPaths::discover()?;
    let city = City::load(&paths)?;
    let places = PlaceIndex::load(&paths, &city)?;
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).map_err(anyhow::Error::msg)?;
    let kc = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let options = StreetOptions::load()?;
    let terrain = Terrain {
        grid: Arc::new(ElevationGrid::load(&paths)?),
        carpet_lift: options.open_ground_lift,
    };
    let rings = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| p.map(f64::from)).collect())
        .collect();
    let street = Arc::new(StreetWorld::build(
        options,
        StreetCity::load()?,
        terrain,
        BuildingIndex::new(rings),
    ));
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (x, z) = pf.to_plan(-122.495712, 37.752461);
    let center = groundscale::plan([x, z]);
    let entry = find_entry(&kc, &street, center)?;
    let record = &kc.records[entry.building as usize];
    let building = &city.buildings[entry.building as usize];
    ensure!(record.id == entry.id, "shell ID mismatch");
    let plan = eo_kit::house_plans::all()
        .iter()
        .find(|p| p.id == HOME)
        .context("plan missing")?;
    let pose = entry.interior.plan_pose.as_ref().context("no pose")?;
    let level = plan.levels.get(LEVEL).context("no level 1")?;
    ensure!(pose.floors.len() > LEVEL, "missing installed floor");
    let room = |id: &str| {
        level
            .rooms
            .iter()
            .find(|r| r.id == id)
            .context("missing room")
    };
    let hall = room("hall")?;
    let links = ROOMS.map(|id| level.doors.iter().find(|d| d.from == "hall" && d.to == id));
    let [Some(a), Some(b)] = links else {
        anyhow::bail!("missing hall connections")
    };
    ensure!(
        a.id != b.id && a.axis == "y" && b.axis == "y" && (a.at[1] - b.at[1]).abs() < 0.01,
        "unexpected hall"
    );
    let place_ids = places
        .by_building(&record.key)
        .iter()
        .chain(places.by_building(&entry.id))
        .copied()
        .collect::<BTreeSet<_>>();
    let addresses = place_ids
        .iter()
        .filter_map(|&id| places.get(id))
        .map(|p| {
            json!({
                "id":p.id,"key":p.building_id,"name":p.name,"kind":format!("{:?}",p.kind)
            })
        })
        .collect::<Vec<_>>();
    let mut materials = MaterialTable::new();
    let items = HouseItems::load(
        &paths.repo_root,
        std::slice::from_ref(plan),
        Some(HOME),
        &mut materials,
    );
    let placements =
        plan.placements
            .iter()
            .map(|p| {
                let key = p.asset.strip_prefix("items/").unwrap_or(&p.asset);
                let loaded = items.as_ref().is_some_and(|items| {
                    [key.to_owned(), format!("{key}__body")].iter().any(|k| {
                        items.lib.get(k).is_some_and(|a| {
                            !a.mesh.positions.is_empty() && !a.mesh.indices.is_empty()
                        })
                    })
                });
                json!({"id":p.id,"asset":p.asset,"room":p.room,"level":p.level,"state":p.state,
            "at":p.at,"world":pose.to_world(p.level,p.at),"yaw_deg":p.yaw_deg,"mesh_loaded":loaded})
            })
            .collect::<Vec<_>>();
    let missing = placements
        .iter()
        .filter(|p| p["mesh_loaded"] == false)
        .collect::<Vec<_>>();
    let boxes = items
        .as_ref()
        .map(|i| i.colliders(plan, &entry.id, pose))
        .unwrap_or_default();
    let mut barrier = entry.barrier.clone();
    for bx in &boxes {
        let rot = DQuat::from_rotation_y(bx.yaw);
        let center = DVec3::from_array(bx.center);
        let half = DVec3::from_array(bx.half);
        let corner = |sx: f64, sy: f64, sz: f64| {
            (center + rot * DVec3::new(half.x * sx, half.y * sy, half.z * sz)).to_array()
        };
        let v = [
            corner(-1., -1., -1.),
            corner(1., -1., -1.),
            corner(1., -1., 1.),
            corner(-1., -1., 1.),
            corner(-1., 1., -1.),
            corner(1., 1., -1.),
            corner(1., 1., 1.),
            corner(-1., 1., 1.),
        ];
        for [a, b, c, d] in [
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
            [4, 5, 6, 7],
        ] {
            barrier.push([v[a], v[b], v[c]]);
            barrier.push([v[a], v[c], v[d]]);
        }
    }
    let site = json!({
        "building":entry.building,"id":entry.id,"key":record.key,"city_id":building.id,
        "address":building.tags.addr,"places":addresses,"ring":entry.ring,
        "floor":entry.floor,"sill":entry.sill,"mouth":entry.mouth,"normal":entry.normal,
        "plan":plan.id,"level":LEVEL,"floors":pose.floors,"mirror":pose.mirror,
        "shift":pose.shift,"width":pose.width,"basis":{"origin":pose.basis.origin,"u":pose.basis.u,"n":pose.basis.n},
        "rooms":level.rooms.iter().map(|r|json!({"id":r.id,"kind":r.kind,"rect":r.rect,"extra":r.extra_rects})).collect::<Vec<_>>(),
        "doors":level.doors.iter().map(|d|json!({"id":d.id,"from":d.from,"to":d.to,"at":d.at,
            "width_m":d.width_m,"height_m":d.height_m,"faces":d.wall_faces_m,"axis":d.axis})).collect::<Vec<_>>(),
        "leaves":entry.interior.interactive_doors.iter().map(|d|json!({"id":d.id,"storey":d.storey,
            "hinge":d.hinge,"closed_centre":d.closed_centre,"half":d.half,"yaw":d.closed_yaw,
            "swing_rad":d.swing_rad,"handle":d.handle_world})).collect::<Vec<_>>(),
        "walk_triangles":entry.walk.len(),"wall_triangles":entry.barrier.len(),
        "solid_boxes":boxes.iter().map(|bx|json!({"center":bx.center,"half":bx.half,"yaw":bx.yaw})).collect::<Vec<_>>(),
        "placements":placements,"missing":missing,
        "scope":"Installed shell and loaded static item boxes, dynamic interior leaves. No exterior approach, occupancy, permission or other floors tested. Missing meshes are omitted, never substituted."
    });
    fs::write(dir.join("stucco.json"), serde_json::to_vec_pretty(&site)?)?;
    let buildings = Arc::new(
        BuildingSet::from_city(&city, PlacementConstants::load()?.construction_lift_m)
            .with_separate_prisms(true),
    );
    let ground = Arc::new(StreetGround::new(street, None));
    let mut cw = CollisionWorld::new(ground, buildings, 2);
    let xy = [(a.at[0] + b.at[0]) / 2., a.at[1] - 0.60];
    cw.load_blocking(
        DVec3::from_array(pose.to_world(LEVEL, [xy[0], xy[1], 0.])),
        32.,
    );
    cw.open_building(entry.building, &entry.ring, &entry.walk, &barrier);
    let mut hi = doors(&entry);
    hi.ensure_colliders(&mut cw, true);
    cw.physics.step();
    let start = stance(&cw, pose, hall, xy).context("no supported common hall start")?;
    let mut trials = Vec::new();
    for door in [a, b] {
        let outcome = trial(
            &mut cw,
            &mut hi,
            &entry,
            pose,
            hall,
            room(&door.to)?,
            door,
            start,
        );
        trials.push(
            outcome
                .unwrap_or_else(|e| json!({"door":door.id,"error":format!("{e:#}"),"pass":false})),
        );
        hi.ensure_colliders(&mut cw, false);
        hi = doors(&entry);
        hi.ensure_colliders(&mut cw, true);
        cw.physics.step();
    }
    let passed = trials.iter().all(|t| t["pass"] == true);
    let report = json!({"shell":entry.id,"level":LEVEL,"hall_start":start.to_array(),
        "fixed_step_s":FIXED_STEP_S,"radius_m":capsule::RADIUS_M,"half_height_m":capsule::HALF_HEIGHT_M,
        "direct_paths_pass":passed,"mesh_coverage_complete":missing.is_empty(),
        "control":"Closed leaf, trigger withheld. No lock state or global no-path inferred.",
        "trials":trials});
    fs::write(dir.join("walk.json"), serde_json::to_vec_pretty(&report)?)?;
    ensure!(
        passed,
        "one or more room passages failed: {}",
        dir.display()
    );
    Ok(())
}
