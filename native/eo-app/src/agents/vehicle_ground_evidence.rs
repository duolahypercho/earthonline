//! Bounded CPU evidence from vehicle rows accepted by the current upload.
use eo_agents::{GpuAgent, GpuModel, CLASS_VEHICLE};
use eo_agents::feed::{TrafficPoses, VehicleSlot};
use eo_agents::library::Library;
use eo_player::{CollisionWorld, Player};
use eo_player::world::layer;
use eo_player::traffic::TrafficChassis;
use eo_render::camera::Camera;
use glam::{Quat, Vec3};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::{Arc, Weak}};

const LIMIT: usize = 32;
const RADIUS_M: f32 = 80.0;

#[derive(Clone, Copy)]
struct Source {
    kind: &'static str,
    id: u64,
    reference: [f32; 3],
}

#[derive(Clone, Copy)]
struct Row {
    index: usize,
    agent: GpuAgent,
    distance2: f32,
    datum_in_view: bool,
    source: Option<Source>,
    matches: usize,
    upload_matches: usize,
    physical_upload: Option<([f32; 3], [f32; 4], f32)>,
}

#[derive(Clone, Copy)]
pub(super) struct Sources<'a> {
    pub base: &'a [GpuAgent],
    pub moving: &'a [VehicleSlot],
    pub parked: &'a [GpuAgent],
    pub extras: &'a [GpuAgent],
    pub owned: &'a [(u64, usize, u32)],
    pub physical: &'a TrafficPoses,
}

#[derive(Default)]
pub(super) struct Evidence {
    rows: Vec<Row>,
    upload_count: usize,
    nearby_vehicle_count: usize,
    eye: Option<Vec3>,
    upload_camera: Option<[u32; 19]>,
    player_proof: Option<PlayerProof>,
    pub(super) starter_owner: Option<(usize, (u32, u32))>,
    starter: Option<Result<Box<StarterSample>, &'static str>>,
    spawn_lease: Option<Weak<eo_sim::stalls::ParkedStart>>,
    spawn_stall: Option<u64>,
    starter_fit: Option<StarterFit>,
    material_cache: Option<MaterialCache>,
}

struct PlayerProof {
    frame: u64,
    driver: usize,
    extras_start: Option<usize>,
    camera: [u32; 19],
    library: Weak<Library>,
    row: Result<Row, &'static str>,
}
struct MaterialCache {
    library: Weak<Library>,
    model: u32,
    report: Value,
}

fn camera_stamp(cam: &Camera) -> [u32; 19] {
    let mut stamp = [0; 19];
    stamp[..3].copy_from_slice(&cam.eye.to_array().map(f32::to_bits));
    stamp[3..].copy_from_slice(&cam.view_proj_rel().to_cols_array().map(f32::to_bits));
    stamp
}

pub(super) fn requested() -> bool {
    std::env::var_os("EO_VEHICLE_GROUND_EVIDENCE").as_deref() == Some(std::ffi::OsStr::new("1"))
}

// Stable upload index breaks equal-distance ties. Never retain more than LIMIT.
fn nearest(list: &[GpuAgent], cam: &Camera, is_vehicle: impl Fn(u32) -> bool) -> (Vec<Row>, usize) {
    let mut rows: Vec<Row> = Vec::with_capacity(LIMIT);
    let vp = cam.view_proj_rel();
    let mut count = 0;
    for (index, agent) in list.iter().enumerate() {
        if !is_vehicle(agent.model) || !agent.scale.is_finite() || agent.scale <= 0. { continue; }
        let offset = Vec3::from(agent.pos) - cam.eye;
        let distance2 = offset.length_squared();
        if !distance2.is_finite() || distance2 > RADIUS_M * RADIUS_M { continue; }
        count += 1;
        // Keep near projected datums before filling unused slots from behind the
        // camera. This is a candidate test only. It doesn't sample depth.
        let clip = vp * offset.extend(1.);
        let datum_in_view = clip.is_finite() && clip.w > 0.
            && clip.x.abs() <= clip.w && clip.y.abs() <= clip.w && (0. ..=clip.w).contains(&clip.z);
        let at = rows.partition_point(|row|
            (!row.datum_in_view, row.distance2, row.index) <= (!datum_in_view, distance2, index)
        );
        if at >= LIMIT { continue; }
        if rows.len() == LIMIT { rows.pop(); }
        rows.insert(at, Row { index, agent: *agent, distance2, datum_in_view, source: None, matches: 0, upload_matches: 0, physical_upload: None });
    }
    for row in &mut rows {
        // Check the whole accepted prefix even if another identical row was
        // excluded by the bounded result limit.
        row.upload_matches = list.iter().filter(|a| same_pose(&row.agent, a)).count();
    }
    (rows, count)
}

fn same_pose(a: &GpuAgent, b: &GpuAgent) -> bool {
    a.model == b.model && a.color == b.color && a.scale.to_bits() == b.scale.to_bits()
        && a.pos.map(f32::to_bits) == b.pos.map(f32::to_bits)
        && a.rot.map(f32::to_bits) == b.rot.map(f32::to_bits)
}

fn bind(rows: &mut [Row], agent: &GpuAgent, source: Source, physical: &TrafficPoses) {
    for row in rows.iter_mut().filter(|row| same_pose(&row.agent, agent)) {
        row.matches += 1;
        if row.matches == 1 && row.upload_matches == 1 && source.kind != "unattributed_extra" {
            row.source = Some(source);
            row.physical_upload = physical.get(&source.id).copied();
        } else {
            row.source = None;
            row.physical_upload = None;
        }
    }
}

fn player_index(id: u64) -> Option<usize> {
    let key = eo_player::damage::PLAYER_KEY;
    let index = id.checked_sub(key)?;
    (index < key).then(|| usize::try_from(index).ok()).flatten()
}

// These are bits and angles in one accepted instance. Shader conditions,
// actuator overrides, visibility and lighting are independent of this sample.
fn uploaded_motion(agent: &GpuAgent) -> Value {
    use eo_sim::output as flags;
    let has = |bit: u16| agent.flags & u32::from(bit) != 0;
    json!({
        "wheel_spin_rad": agent.anim, "speed_mps": agent.speed,
        "brake_flag": has(flags::FLAG_BRAKING),
        "headlamps_flag": has(flags::FLAG_HEADLAMPS),
        "reverse_flag": has(flags::FLAG_REVERSE),
        "turn_left_flag": has(flags::FLAG_TURN_LEFT),
        "turn_right_flag": has(flags::FLAG_TURN_RIGHT),
        "blink_on_flag": agent.flags & eo_agents::AGENT_BLINK_ON != 0,
        "emergency_strobe_flag": has(flags::FLAG_EMERGENCY_STROBE)
    })
}

const WHEELS: [&str; 4] = ["FL", "FR", "RL", "RR"];

// Sample the controller's last completed wheel solve. The physics contacts
// can lead the interpolated mesh. Never use the visual radius or a nearby
// surface estimate to fill in an absent controller hit.
fn controller_wheels(
    car: &eo_player::vehicle::Vehicle, cw: &CollisionWorld,
    vp: &glam::Mat4, eye: Vec3, size: [u32; 2],
) -> Option<Vec<Value>> {
    let wheels = car.controller.wheels();
    if wheels.len() != WHEELS.len() { return None; }
    Some(wheels.iter().zip(WHEELS).map(|(w, label)| {
        let hit = w.raycast_info();
        let point = Vec3::from_array(hit.contact_point_ws.to_array());
        let normal = hit.contact_normal_ws;
        let contact = (hit.is_in_contact && point.is_finite() && normal.is_finite()).then(|| {
            json!({
                "point_m": point.to_array(), "normal": normal.to_array(),
                "tile_resident": cw.is_resident(point.x.into(), point.z.into()),
                "projection": project(vp, eye, size, point)
            })
        });
        json!({
            "wheel": label, "steer_rad": w.steering, "rotation_rad": w.rotation,
            "hit": hit.is_in_contact, "contact": contact
        })
    }).collect())
}

fn drawn_matches(player: &Player, cw: &CollisionWorld, index: usize, agent: &GpuAgent) -> bool {
    let drawn = player.drawn_vehicle_datum(index, cw).as_vec3().to_array();
    let (_, rot) = player.drawn_vehicle_pose(index, cw);
    rot.is_finite() && drawn.into_iter().all(f32::is_finite)
        && agent.pos.map(f32::to_bits) == drawn.map(f32::to_bits)
        && agent.rot.map(f32::to_bits) == rot.to_array().map(|v| (v as f32).to_bits())
}

// Called only after an unambiguous source join. The player flag alone
// includes unoccupied owned cars. Compare against the renderer-time pose,
// while reporting the separate current, uninterpolated chassis below.
fn player_motion(
    id: u64, agent: &GpuAgent, player: &Player, cw: &CollisionWorld,
    vp: &glam::Mat4, eye: Vec3, size: [u32; 2],
) -> Option<Value> {
    let index = player_index(id)?;
    let car = player.vehicles.get(index)?;
    let driver = player.mode == eo_player::Mode::Driving(index);
    let drawn_match = drawn_matches(player, cw, index, agent);
    // Keep the expanded readout bounded to the starter and current car.
    let wheels = if index == 0 || driver {
        controller_wheels(car, cw, vp, eye, size)
    } else { None };
    Some(json!({
        "vehicle_index": index, "active_driver": driver, "drawn_pose_match": drawn_match,
        "speed_mps": car.forward_speed(cw), "brake": car.controls.brake,
        "handbrake": car.controls.handbrake, "controller_wheels": wheels
    }))
}

fn bind_sources(rows: &mut [Row], source: Sources<'_>) {
    for slot in source.moving {
        if let Some(agent) = source.base.get(slot.index) {
            let kind = if slot.id >> 63 != 0 { "corridor" } else { "regional_traffic" };
            bind(rows, agent, Source { kind, id: slot.id, reference: agent.pos }, source.physical);
        }
    }
    for original in source.parked {
        let id = super::parked_id(original);
        let mut agent = *original;
        if let Some(&(pos, rot, speed)) = source.physical.get(&id) {
            agent.pos = pos;
            agent.rot = rot;
            agent.speed = speed;
        }
        bind(rows, &agent, Source { kind: "parked", id, reference: original.pos }, source.physical);
    }
    for &(id, index, model) in source.owned {
        if let Some(agent) = source.extras.get(index).filter(|agent| agent.model == model) {
            let kind = if player_index(id).is_some() { "player_vehicle" } else { "unattributed_extra" };
            bind(rows, agent, Source { kind, id, reference: agent.pos }, source.physical);
        }
    }
}

impl Evidence {
    pub(super) fn clear(&mut self) {
        self.rows.clear();
        self.upload_count = 0;
        self.nearby_vehicle_count = 0;
        self.eye = None;
        self.upload_camera = None;
        self.player_proof = None;
        self.starter = None;
    }

    pub(super) fn capture(&mut self, list: &[GpuAgent], lib: &Library, cam: &Camera, source: Sources<'_>) {
        // Even an unarmed replacement upload invalidates the previous join.
        self.player_proof = None;
        self.starter = None;
        let (mut rows, count) = nearest(list, cam, |model| {
            lib.models.get(model as usize).is_some_and(|m| m.class == CLASS_VEHICLE)
        });
        bind_sources(&mut rows, source);
        self.rows = rows;
        self.upload_count = list.len();
        self.nearby_vehicle_count = count;
        self.eye = Some(cam.eye);
        self.upload_camera = Some(camera_stamp(cam));
    }

    pub(super) fn capture_player_proof(
        &mut self, list: &[GpuAgent], lib: &Arc<Library>, cam: &Camera,
        sources: Sources<'_>, frame: u64, driver: usize, extras_start: Option<usize>,
    ) {
        // Retain one extra candidate independently of the nearest-32
        // ground sample. Its source still has to resolve uniquely across
        // the entire accepted upload and all original source classes.
        let row = player_candidate(list, lib, cam, sources, driver, extras_start);
        if let Ok(row) = &row {
            let model = row.agent.model;
            let identity = Arc::downgrade(lib);
            if !self.material_cache.as_ref().is_some_and(|cache|
                cache.model == model && cache.library.ptr_eq(&identity))
            {
                let report = material_inventory(lib, model)
                    .unwrap_or_else(|reason| json!({"status":"unavailable","reason":reason}));
                self.material_cache = Some(MaterialCache { library:identity,model,report });
            }
        }
        self.player_proof = Some(PlayerProof {
            frame,driver,extras_start,camera:camera_stamp(cam),library:Arc::downgrade(lib),row,
        });
    }

    pub(super) fn player_proof(
        &self, lib: &Arc<Library>, frame: u64, cam: &Camera, viewport: [u32; 2],
        cw: &CollisionWorld, player: &Player, atlas: Option<&Value>,
    ) -> Value {
        let unavailable = |reason| json!({"status":"unavailable","reason":reason,"presented_frame":frame});
        let Some(proof) = &self.player_proof else { return unavailable("no_current_armed_player_upload"); };
        if proof.frame != frame || proof.camera != camera_stamp(cam)
            || !proof.library.ptr_eq(&Arc::downgrade(lib)) || viewport.contains(&0)
        {
            return unavailable("frame_camera_or_library_mismatch");
        }
        if player.mode != eo_player::Mode::Driving(proof.driver) {
            return unavailable("driver_changed");
        }
        let row = match &proof.row { Ok(row) => row, Err(reason) => return unavailable(*reason) };
        let Some(source) = row.source else { return unavailable("no_owned_source"); };
        let Some(model) = lib.models.get(row.agent.model as usize) else { return unavailable("missing_model"); };
        let material = self.material_cache.as_ref().filter(|cache|
            cache.model == row.agent.model && cache.library.ptr_eq(&proof.library)).map(|cache| &cache.report);
        let vp = cam.view_proj_rel();
        let Some(controller) = player_motion(source.id, &row.agent, player, cw, &vp, cam.eye, viewport) else {
            return unavailable("missing_driver_controller");
        };
        if controller["active_driver"] != true
            || controller["vehicle_index"].as_u64() != Some(proof.driver as u64)
        {
            return unavailable("controller_driver_mismatch");
        }
        if controller["drawn_pose_match"] != true {
            return unavailable("controller_pose_mismatch");
        }
        json!({
            "status":"upload_joined","presented_frame":frame,
            "camera":{"eye_m":cam.eye.to_array(),"view_proj_cols":vp.to_cols_array(),"viewport":viewport},
            "vehicle_id_hex":format!("{:016x}",source.id), "driver_index":proof.driver,
            "extras_start":proof.extras_start,
            "driver_extra_index":proof.extras_start.and_then(|start| row.index.checked_sub(start)),
            "upload_index":row.index,"upload_count":self.upload_count,"model":row.agent.model,
            "model_name":lib.meta.model_names.get(row.agent.model as usize),
            "paint":format!("{:08x}", row.agent.color),"flags":row.agent.flags,"scale":row.agent.scale,
            "datum_m":row.agent.pos,"rotation":row.agent.rot,"datum_in_view":row.datum_in_view,
            "identity_match_count":row.matches,"upload_pose_match_count":row.upload_matches,
            "uploaded_motion":uploaded_motion(&row.agent),
            "controller":controller,"post_upload_player_tick":player.ticks,
            "materials":material,
            "headlamp_map":headlamp_join(row,&super::headlamps::uploaded_lamp_models(lib)[row.agent.model as usize],frame,atlas), // as the GPU has it
            "scope":"Accepted CPU upload and exact optional atlas winner join. Cooked material ranges, candidate projection, selected map, redraw, depth and cluster membership do not measure winning material/light pixels or optical quality."
        })
    }

    #[cfg(test)]
    pub(super) fn report(&self, lib: &Library, cam: &Camera, viewport: [u32; 2], cw: &CollisionWorld, player: &Player) -> Value {
        self.report_at(lib, cam, viewport, cw, player, StarterFrame::default())
    }

    pub(super) fn report_at(&self, lib: &Library, cam: &Camera, viewport: [u32; 2],
        cw: &CollisionWorld, player: &Player, frame: StarterFrame) -> Value {
        let vp = cam.view_proj_rel();
        // Displaced parked cars can retain poses without live bodies. Match
        // only chassis colliders that the contact system names for a selected ID.
        let selected = self.starter.as_ref().and_then(|s| s.as_ref().ok());
        let named_colliders: Vec<_> = if self.rows.is_empty() && selected.is_none() {
            Vec::new()
        } else { cw.physics.colliders.iter().filter_map(|(handle, collider)| {
            if !collider.collision_groups().memberships.contains(layer::VEHICLE) { return None; }
            let (id, _, _) = cw.contact_traffic.driver_of(handle)?;
            (self.rows.iter().any(|row| row.source.is_some_and(|s| s.id == id))
                || selected.is_some_and(|s| s.near.iter().any(|n| n.id == id))).then_some((id, handle))
        }).collect() };
        let contacts = |collider| {
            let mut all = 0;
            let mut vehicles = 0;
            for pair in cw.physics.narrow_phase.contact_pairs_with(collider) {
                if !pair.has_any_active_contact()
                    || !pair.manifolds().iter().any(|m| m.points.iter().any(|p| p.dist <= 0.02)) { continue; }
                all += 1;
                let other = if pair.collider1 == collider { pair.collider2 } else { pair.collider1 };
                if cw.physics.colliders.get(other).is_some_and(|c| c.collision_groups().memberships.contains(layer::VEHICLE)) {
                    vehicles += 1;
                }
            }
            json!({"active_body_contacts":all,"active_vehicle_contacts":vehicles})
        };
        // The last completed solve can predate a fit performed on this upload.
        // Report the physics engine's pairs, never infer separation from a zero.
        let partners = |collider| {
            let mut pairs = Vec::with_capacity(PARTNERS);
            let mut parked = [None; PARTNERS];
            let mut total = 0usize;
            let mut invalid = false;
            for pair in cw.physics.narrow_phase.contact_pairs_with(collider) {
                if !pair.has_any_active_contact() { continue; }
                let other = if pair.collider1 == collider { pair.collider2 } else { pair.collider1 };
                let Some(c) = cw.physics.colliders.get(other) else { invalid = true; continue };
                if !c.collision_groups().memberships.contains(layer::VEHICLE) { continue; }
                let solver = pair.solver_manifolds().iter().flat_map(|m| m.data.solver_contacts.iter());
                let Some(solver_dist) = minimum_distance(solver.map(|p| p.dist)) else {
                    invalid = true;
                    continue;
                };
                let points = pair.manifolds().iter().flat_map(|m| m.points.iter());
                let Some(dist) = minimum_distance(points.map(|p| p.dist)) else {
                    invalid = true;
                    continue;
                };
                total += 1;
                if pairs.len() == PARTNERS { continue; }
                let slot = player.vehicles.iter().position(|v| v.collider == other);
                let (kind, id) = match (slot, cw.contact_traffic.driver_of(other)) {
                    (Some(i), None) => ("owned", Some(eo_player::damage::PLAYER_KEY | i as u64)),
                    (None, Some((key, parked, _))) => (if parked { "parked" } else { "traffic" }, Some(key)),
                    _ => ("unresolved", None),
                };
                if kind == "parked" { parked[pairs.len()] = id; }
                pairs.push(json!({
                    "kind":kind, "id_hex":id.map(|k| format!("{k:016x}")),
                    "collider":other.into_raw_parts(), "min_dist_m":dist,
                    "manifold_penetrating":dist < 0., "solver_min_dist_m":solver_dist,
                }));
            }
            PairSet { total, invalid, parked,
                raw: json!({"vehicle_pairs":pairs, "total":total, "truncated":total > PARTNERS,
                    "invalid":invalid}) }
        };
        let live_parked = |id: u64| {
            let (_, handle) = named_colliders.iter().find(|(key, _)| *key == id)?;
            if !cw.contact_traffic.driver_of(*handle)?.1 { return None; }
            let c = cw.physics.colliders.get(*handle)?;
            let (at, half) = eo_player::vehicle::outer_box(c.shape())?;
            Some(json!({
                "collider":(*handle).into_raw_parts(), "outer_half_m":half.to_array(),
                "world_center_m":(*c.position() * at).to_array(),
                "rotation":c.position().rotation.to_array(), "last_solve":partners(*handle).raw,
            }))
        };
        let starter = self.starter.as_ref().map(|sample| {
            let report = sample.as_ref().map_err(|reason| *reason).and_then(|s| {
                s.report(lib, cam, viewport, cw, player, self, &frame,
                    |car| partners(car.collider), live_parked)
            });
            report.unwrap_or_else(|why| json!({"status":"unavailable", "reason":why}))
        });
        let cars: Vec<_> = self.rows.iter().filter_map(|row| {
            let agent = &row.agent;
            let model = lib.models.get(agent.model as usize)?;
            let body_center = Vec3::from(agent.pos) + Quat::from_array(agent.rot) * (Vec3::from(model.center) * agent.scale);
            let body = row.source.and_then(|s| {
                if s.kind == "player_vehicle" {
                    let car = player.vehicles.get(player_index(s.id)?)?;
                    let (_, rot) = car.pose(cw);
                    Some(json!({
                        "datum_m":car.datum(cw).to_array(), "rotation":rot.to_array(),
                        "wheels_in_contact":car.wheels_in_contact(), "chassis_contacts":contacts(car.collider),
                    "player_motion":player_motion(s.id, agent, player, cw, &vp, cam.eye, viewport)
                    }))
                } else {
                    let (_, pos, rot, speed) = cw.contact_traffic.poses(cw).find(|(id, ..)| *id == s.id)?;
                    let chassis = named_colliders.iter().find(|(id, _)| *id == s.id).map(|(_, handle)| contacts(*handle));
                    Some(json!({"datum_m":pos, "rotation":rot, "speed_mps":speed,
                        "chassis_contacts":chassis, "wheels_in_contact":Value::Null}))
                }
            });
            let wheels = wheel_rows(agent, model, &vp, cam.eye, viewport, cw);
            Some(json!({
                "upload_index":row.index, "model":agent.model, "name":lib.meta.model_names.get(agent.model as usize),
                "paint":format!("{:08x}", agent.color), "flags":agent.flags, "scale":agent.scale,
                "datum_m":agent.pos, "rotation":agent.rot, "steer_rad":agent.steer,
                "uploaded_motion":uploaded_motion(agent),
                "distance_m":row.distance2.sqrt(), "datum_in_view":row.datum_in_view, "identity_match_count":row.matches,
                "upload_pose_match_count":row.upload_matches,
                "source":row.source.map(|s| json!({"kind":s.kind,"id_hex":format!("{:016x}", s.id),
                    "source_reference_m":s.reference,
                    "source_reference_kind":match s.kind {
                        "parked" => "authored_parking_pose",
                        "player_vehicle" => "player_extra_pose",
                        _ => "posed_feed_before_filters"
                    }})),
                "physical_upload":row.physical_upload.map(|(pos, rot, speed)| json!({"datum_m":pos,"rotation":rot,"speed_mps":speed})),
                "physical_current":body,
                "projected_body_center":project(&vp, cam.eye, viewport, body_center),
                "wheel_geometry_status":if wheels.is_some() { "available" } else { "unavailable_invalid_or_degenerate_wheel_geometry" },
                "wheels":wheels
            }))
        }).collect();
        json!({
            "source":"accepted_cpu_upload", "projection":"source_camera_without_temporal_jitter",
            "support":"surface_below_estimate", "physical_current_sample":"post_upload",
            "post_upload_player_tick":player.ticks,
            "upload_recorded":self.eye.is_some(), "capture_eye_m":self.eye.map(|eye| eye.to_array()),
            "projected_eye_m":cam.eye.to_array(), "forward":cam.forward().to_array(), "viewport":viewport,
            "fov_y_deg":cam.fov_y_deg, "upload_count":self.upload_count,
            "nearby_vehicle_count":self.nearby_vehicle_count, "radius_m":RADIUS_M, "limit":LIMIT,
            "cars":cars, "starter":starter
        })
    }
}

// Resolve the concrete accepted slot. Searching by transform can relabel
// an earlier matching row when the upload is truncated before the driver.
fn driver_upload_slot(
    list: &[GpuAgent], extras_start: Option<usize>, offset: usize, extra: &GpuAgent,
) -> Result<usize, &'static str> {
    let index = extras_start.ok_or("missing_driver_extra_prefix")?
        .checked_add(offset).ok_or("driver_slot_overflow")?;
    let actual = list.get(index).ok_or("driver_upload_truncated")?;
    // Dusk culling may suppress a vehicle by setting only FLAG_PARKED.
    // Do not transfer the unmodified row's lights to the accepted slot.
    let mut expected = *extra;
    expected.flags |= actual.flags & eo_render::agents::FLAG_PARKED;
    if bytemuck::bytes_of(&expected) != bytemuck::bytes_of(actual) {
        return Err("driver_slot_payload_mismatch");
    }
    if list.iter().enumerate().any(|(i, a)| i != index && same_pose(a, extra)) {
        return Err("duplicate_driver_upload");
    }
    Ok(index)
}

// A separate, request-only snapshot. The on-foot camera often looks away
// from the starter and can fill the projected vehicle list with street props.
const NEIGHBORS: usize = 4;
const NEIGHBOR_M: f32 = 15.;
const PARTNERS: usize = 6;
type MeshBox = (Vec3, Vec3);
type Handle = (u32, u32);

#[derive(Default)]
pub(super) struct StarterFrame {
    pub(super) solve: Option<(u64, u64)>,
    pub(super) upload_tick: u64,
    pub(super) reservation: Option<(Weak<eo_sim::stalls::ParkedStart>, usize, Handle)>,
}

#[derive(Clone, Copy, PartialEq)]
struct StarterFit {
    slot: usize, body: Handle, collider: Handle, model: u32, tick: u64,
}

fn minimum_distance(distances: impl IntoIterator<Item = f32>) -> Option<f32> {
    let mut closest = f32::INFINITY;
    for distance in distances {
        if !distance.is_finite() { return None; }
        closest = closest.min(distance);
    }
    closest.is_finite().then_some(closest)
}

struct PairSet {
    raw: Value,
    total: usize,
    invalid: bool,
    parked: [Option<u64>; PARTNERS],
}

impl PairSet {
    // This witness joins promoted parked contacts only. Other contacts remain
    // in raw evidence, including kinematic or unidentifiable colliders.
    fn verdict(&self, matched: impl Fn(u64) -> bool) -> &'static str {
        if self.invalid { return "invalid_solve_pair"; }
        if self.total > PARTNERS { return "truncated_pairs"; }
        if self.total == 0 { return "no_vehicle_pairs_reported"; }
        if self.parked[..self.total].iter().all(|id| id.is_some_and(&matched)) {
            "matched_parked_contacts"
        } else {
            "unmatched_vehicle_pair"
        }
    }
}

struct ParkedSample {
    index: usize,
    id: u64,
    distance2: f32,
    original: GpuAgent,
    posed: GpuAgent,
    mesh: Option<MeshBox>,
    unique: bool,
    accepted: bool,
    from_physics: bool,
}

struct StarterSample {
    slot: usize,
    camera: [u32; 19],
    library: Weak<Library>,
    row: Row,
    mesh: Option<MeshBox>,
    total: usize,
    near: Vec<ParkedSample>,
}

fn mesh_box(bounds: Option<MeshBox>) -> Option<Value> {
    bounds.map(|(lo, hi)| json!({"min_m":lo.to_array(), "max_m":hi.to_array()}))
}

impl Evidence {
    pub(super) fn set_spawn_lease(&mut self, lease: Option<Weak<eo_sim::stalls::ParkedStart>>) {
        self.spawn_stall = lease.as_ref().and_then(Weak::upgrade).and_then(|s| s.stall_id);
        self.spawn_lease = lease;
    }

    pub(super) fn note_fit(&mut self, slot: usize, model: u32, car: &eo_player::vehicle::Vehicle, tick: u64) {
        if slot == self.starter_owner.map_or(0, |o| o.0) {
            self.starter_fit = Some(StarterFit {
                slot, model, tick, body: car.body.into_raw_parts(), collider: car.collider.into_raw_parts(),
            });
        }
    }

    pub(super) fn capture_starter(
        &mut self, list: &[GpuAgent], full_len: usize, lib: &Arc<Library>, cam: &Camera,
        sources: Sources<'_>, extras_start: Option<usize>, chassis: &[Option<TrafficChassis>],
    ) {
        // No reservation on the old path. Slot zero is only a candidate
        // and will require a sole owned vehicle at report time.
        let slot = self.starter_owner.map_or(0, |(i, _)| i);
        let mesh = |a: &GpuAgent| {
            let Some(TrafficChassis::Mesh { min, max, .. }) = chassis.get(a.model as usize)? else {
                return None;
            };
            (a.scale.to_bits() == (eo_data::groundscale::vehicles() as f32).to_bits()
                && min.is_finite() && max.is_finite() && min.cmplt(*max).all()).then_some((*min, *max))
        };
        self.starter = Some((|| {
            let row = player_candidate(list, lib, cam, sources, slot, extras_start)?;
            let datum = Vec3::from(row.agent.pos);
            // Parked rows are the last append before upload. Keep authored
            // neighbors even when physics displaced them beyond the radius.
            let prefix = full_len.checked_sub(sources.parked.len()).ok_or("invalid_parked_prefix")?;
            let mut near: Vec<ParkedSample> = Vec::with_capacity(NEIGHBORS);
            let mut total = 0;
            for (i, original) in sources.parked.iter().enumerate() {
                let id = super::parked_id(original);
                let mut posed = *original;
                if let Some(&(pos, rot, speed)) = sources.physical.get(&id) {
                    posed.pos = pos;
                    posed.rot = rot;
                    posed.speed = speed;
                }
                let distance2 = datum.distance_squared(Vec3::from(original.pos))
                    .min(datum.distance_squared(Vec3::from(posed.pos)));
                if !distance2.is_finite() || distance2 > NEIGHBOR_M * NEIGHBOR_M { continue; }
                total += 1;
                let at = near.partition_point(|p| p.distance2 <= distance2);
                if at == NEIGHBORS { continue; }
                if near.len() == NEIGHBORS { near.pop(); }
                near.insert(at, ParkedSample {
                    index: prefix + i, id, distance2, original: *original, posed, mesh: mesh(original),
                    unique: false, accepted: false, from_physics: sources.physical.contains_key(&id),
                });
            }
            for p in &mut near {
                p.unique = sources.parked.iter().filter(|a| super::parked_id(a) == p.id).take(2).count() == 1;
                p.accepted = p.unique && driver_upload_slot(list, Some(p.index), 0, &p.posed).is_ok();
            }
            Ok(Box::new(StarterSample {
                slot, camera: camera_stamp(cam), library: Arc::downgrade(lib),
                mesh: mesh(&row.agent), row, total, near,
            }))
        })());
    }
}

impl StarterSample {
    fn report(
        &self, lib: &Library, cam: &Camera, viewport: [u32; 2], cw: &CollisionWorld, player: &Player,
        evidence: &Evidence, frame: &StarterFrame, partners: impl Fn(&eo_player::vehicle::Vehicle) -> PairSet,
        live_parked: impl Fn(u64) -> Option<Value>,
    ) -> Result<Value, &'static str> {
        if self.camera != camera_stamp(cam) || !std::ptr::eq(self.library.as_ptr(), lib) {
            return Err("starter_camera_or_library_changed");
        }
        let car = player.vehicles.get(self.slot).ok_or("starter_missing")?;
        let owner = evidence.starter_owner;
        let origin = match owner {
            Some((slot, body)) if slot == self.slot && body == car.body.into_raw_parts() => {
                if evidence.spawn_lease.is_some() { "reservation_at_start" } else { "original_starter_at_spawn" }
            }
            Some(_) => return Err("starter_replaced"),
            None if player.vehicles.len() == 1 => "sole_owned_vehicle_unconfirmed_spawn",
            None => return Err("no_unique_unleased_candidate"),
        };
        let row = &self.row;
        let a = &row.agent;
        let id = row.source.ok_or("starter_source_missing")?.id;
        let live = eo_player::damage::CarRef::of(&cw.physics, id, car, None).ok_or("starter_chassis_missing")?;
        let vp = cam.view_proj_rel();
        let mut motion = player_motion(id, a, player, cw, &vp, cam.eye, viewport).ok_or("starter_motion_missing")?;
        if motion["controller_wheels"].is_null() {
            motion["controller_wheels"] = json!(controller_wheels(car, cw, &vp, cam.eye, viewport));
        }
        // fit_chassis_bounds lifts a nonpositive floor to the sill. Compare
        // against the live collider, not the authored spawn envelope.
        let error = self.mesh.map(|(min, max)| {
            let mut lo = min.as_dvec3();
            let hi = max.as_dvec3();
            if lo.y <= 0. { lo.y = car.spec.sill_y.min(hi.y * 0.5); }
            (live.min - lo).abs().max((live.max - hi).abs()).max_element()
        });
        // A loader may briefly hold a strong reference after departure. Only
        // the owner in play, still passing Reservation::remains, can attest it.
        let active = frame.reservation.as_ref().is_some_and(|(lease, slot, body)| {
            owner == Some((*slot, *body)) && evidence.spawn_lease.as_ref().is_some_and(|s| s.ptr_eq(lease))
                && lease.upgrade().is_some_and(|s| s.stall_id == evidence.spawn_stall)
        });
        let fit = evidence.starter_fit.filter(|f| f.slot == self.slot && f.model == a.model
            && f.body == car.body.into_raw_parts() && f.collider == car.collider.into_raw_parts());
        let elapsed = fit.and_then(|f| player.ticks.checked_sub(f.tick));
        let solved = frame.solve.is_some_and(|(start, end)| start < end && end == frame.upload_tick
            && end == player.ticks && fit.is_some_and(|f| f.tick <= start));
        let pairs = partners(car);
        let posed_match = |p: &ParkedSample| p.unique && p.accepted && p.from_physics &&
            cw.contact_traffic.poses_at(cw, player.step_alpha()).any(|(id, pos, rot, speed)| {
                id == p.id && pos.into_iter().chain(rot).chain([speed]).all(f32::is_finite)
                    && pos.map(f32::to_bits) == p.posed.pos.map(f32::to_bits)
                    && rot.map(f32::to_bits) == p.posed.rot.map(f32::to_bits)
                    && speed.to_bits() == p.posed.speed.to_bits()
            });
        // Bound independent f32 rounding of the centre, half extents and
        // border radius. It is not a permissible separation between cars.
        let fit_matches = error.is_some_and(|x| x <= 8. * f64::from(f32::EPSILON)
            * live.min.abs().max(live.max.abs()).max_element().max(car.spec.height).max(1.));
        let verdict = if owner.is_none() {
            "unconfirmed_starter"
        } else if evidence.spawn_lease.is_some() && !active {
            "inactive_reservation"
        } else if !drawn_matches(player, cw, self.slot, a) {
            "stale_starter_upload"
        } else if fit.is_none() || !fit_matches {
            "unconfirmed_fit"
        } else if !solved {
            "no_current_post_fit_solve"
        } else {
            pairs.verdict(|id| self.near.iter().any(|p| p.id == id && posed_match(p)))
        };
        let neighbors: Vec<_> = self.near.iter().map(|p| json!({
            "physics_upload_match":posed_match(p),
            "id_hex":format!("{:016x}", p.id), "unique_parked_id":p.unique,
            "model":p.original.model, "scale":p.original.scale, "mesh_local":mesh_box(p.mesh),
            "authored_datum_m":p.original.pos, "authored_rotation":p.original.rot,
            "upload_index":p.accepted.then_some(p.index),
            "uploaded_datum_m":p.accepted.then_some(p.posed.pos),
            "uploaded_rotation":p.accepted.then_some(p.posed.rot),
            "physical_current":if p.unique { live_parked(p.id) } else { None },
        })).collect();
        let chassis = json!({
            "body":car.body.into_raw_parts(), "collider":car.collider.into_raw_parts(),
            "datum_m":car.datum(cw).to_array(), "rotation":car.pose(cw).1.to_array(),
            "local_min_m":live.min.to_array(), "local_max_m":live.max.to_array(),
            "fit_max_error_m":error, "wheels_in_contact":car.wheels_in_contact(),
            "player_motion":motion, "last_solve":pairs.raw,
            "contact_verdict":verdict, "fit_tick":fit.map(|f| f.tick),
            "fit_matches_mesh":fit_matches, "ticks_since_fit":elapsed,
            "advance_ticks":frame.solve, "upload_tick":frame.upload_tick,
            "solved_after_fit_this_frame":solved,
        });
        Ok(json!({
            "status":"accepted_cpu_upload", "identity":origin, "vehicle_index":self.slot,
            "reservation":{"active":active, "at_start":evidence.spawn_lease.is_some(),
                "spawn_stall_id_hex":evidence.spawn_stall.map(|s| format!("{s:016x}")),
                "active_stall_id_hex":evidence.spawn_stall.filter(|_| active).map(|s| format!("{s:016x}"))},
            "id_hex":format!("{id:016x}"), "upload_index":row.index,
            "model":a.model, "name":lib.meta.model_names.get(a.model as usize),
            "scale":a.scale, "datum_in_view":row.datum_in_view,
            "datum_m":a.pos, "rotation":a.rot, "mesh_local":mesh_box(self.mesh),
            "physical_current":chassis, "post_upload_player_tick":player.ticks,
            "mesh_source":"scaled_mirror_trimmed_library_chassis_or_null",
            "neighbors_source":"resident_parked_min_authored_or_posed_distance",
            "neighbor_radius_m":NEIGHBOR_M, "neighbors_total":self.total,
            "neighbors_truncated":self.total > NEIGHBORS, "neighbors":neighbors,
            "limits":"CPU poses only. Raw pairs may predate fitting. Matched solver pairs include predictive contacts. Signed distances refer to the contact update. They do not prove current mesh overlap or continuous clearance."
        }))
    }
}

fn player_candidate(
    list: &[GpuAgent], lib: &Library, cam: &Camera, sources: Sources<'_>, driver: usize,
    extras_start: Option<usize>,
) -> Result<Row, &'static str> {
    let id = eo_player::damage::PLAYER_KEY | u64::try_from(driver).map_err(|_| "invalid_driver_index")?;
    if player_index(id) != Some(driver) { return Err("invalid_driver_namespace"); }
    let mut own = sources.owned.iter().filter(|(key,_,_)| *key == id);
    let &(_, index, model) = own.next().ok_or("no_driver_extra")?;
    if own.next().is_some() { return Err("ambiguous_driver_extra"); }
    let extra = sources.extras.get(index).filter(|a| a.model == model).ok_or("invalid_driver_extra")?;
    let index = driver_upload_slot(list, extras_start, index, extra)?;
    let agent = &list[index];
    let Some(model) = lib.models.get(agent.model as usize) else { return Err("missing_driver_model"); };
    if model.class != CLASS_VEHICLE || !agent.scale.is_finite() || agent.scale <= 0. {
        return Err("invalid_driver_model");
    }
    let offset = Vec3::from(agent.pos) - cam.eye;
    let distance2 = offset.length_squared();
    if !distance2.is_finite() { return Err("invalid_driver_pose"); }
    let clip = cam.view_proj_rel() * offset.extend(1.);
    let datum_in_view = clip.is_finite() && clip.w > 0. && clip.x.abs() <= clip.w
        && clip.y.abs() <= clip.w && (0. ..=clip.w).contains(&clip.z);
    let mut row = Row { index,agent:*agent,distance2,datum_in_view,source:None,
        matches:0,upload_matches:1,physical_upload:None };
    bind_sources(std::slice::from_mut(&mut row), sources);
    if row.matches != 1 || !row.source.is_some_and(|s| s.kind == "player_vehicle" && s.id == id) {
        return Err("ambiguous_driver_source");
    }
    Ok(row)
}

const MATERIAL_REFS: usize = 2_000_000;
const MATERIAL_ROWS: usize = 64;

fn role_name(role: u32) -> &'static str {
    match role {
        0=>"untagged", 1=>"glass", 2=>"glass_tint", 3=>"tyre", 4=>"plate", 5=>"chrome",
        6=>"lamp_lens", 7=>"interior", 8=>"wheel", 9=>"trim", 10=>"lamp_reflector",
        11=>"emergency", 12=>"brake", 13=>"livery", 14=>"badge", _=>"unknown",
    }
}

fn material_inventory(lib: &Library, model: u32) -> Result<Value, &'static str> {
    let body = lib.models.get(model as usize).filter(|m| m.class == CLASS_VEHICLE)
        .ok_or("no_vehicle_model")?;
    let mut meshes = BTreeMap::<u32, Vec<usize>>::new();
    let mut missing = Vec::new();
    for (lod, &mesh) in body.meshes.iter().enumerate() {
        if mesh == eo_agents::NO_MESH { missing.push(lod); } else { meshes.entry(mesh).or_default().push(lod); }
    }
    let mut remaining = MATERIAL_REFS;
    let mut out = Vec::new();
    for (id,lods) in meshes {
        let mesh = lib.meshes.get(id as usize).ok_or("invalid_mesh")?;
        let rows = mesh_material_rows(mesh, &lib.indices, &lib.vertices, &lib.materials, &mut remaining)?;
        out.push(json!({"mesh":id,"lods":lods,"base_vertex":mesh.base_vertex,
            "opaque_indices":mesh.index_count,"blend_indices":mesh.glass_count,"material_rows":rows}));
    }
    if out.is_empty() { return Err("no_body_mesh"); }
    Ok(json!({"status":"cooked_ranges","mesh_count":out.len(),"meshes":out,"missing_lods":missing,
        "index_references":MATERIAL_REFS-remaining,"index_reference_limit":MATERIAL_REFS,
        "material_rows_per_mesh_limit":MATERIAL_ROWS,
        "scope":"Only the listed cooked LOD ranges contribute. Counts include degenerate or occluded triangles. No current LOD, area, texture residency, paint finish or winning pixels inferred."}))
}

fn mesh_material_rows(
    mesh: &eo_agents::GpuMesh, indices: &[u32], vertices: &[eo_agents::AgentVertex],
    materials: &[eo_agents::AgentMaterial], remaining: &mut usize,
) -> Result<Vec<Value>, &'static str> {
    use eo_agents::*;
    if mesh.index_count == 0 && mesh.glass_count == 0 {
        return Err("empty_body_ranges");
    }
    if mesh.index_count != 0 && mesh.glass_count != 0 {
        let opaque_end = mesh.first_index.checked_add(mesh.index_count).ok_or("invalid_mesh_range")?;
        let blend_end = mesh.glass_first.checked_add(mesh.glass_count).ok_or("invalid_mesh_range")?;
        if mesh.first_index < blend_end && mesh.glass_first < opaque_end {
            return Err("overlapping_material_ranges");
        }
    }
    let mut counts = BTreeMap::<u32,[usize;2]>::new();
    for (kind,(first,count)) in [(mesh.first_index,mesh.index_count),(mesh.glass_first,mesh.glass_count)].into_iter().enumerate() {
        if count == 0 { continue; }
        if count%3 != 0 { return Err("nontriangle_mesh_range"); }
        *remaining = remaining.checked_sub(count as usize).ok_or("material_index_budget")?;
        let end = first.checked_add(count).ok_or("invalid_mesh_range")?;
        let range = indices.get(first as usize..end as usize).ok_or("invalid_mesh_range")?;
        for triangle in range.chunks_exact(3) {
            // Count only complete homogeneous primitives. A mixed tag
            // cannot certify three material uses at a flat-shaded ID.
            let mut ids = [0_u32; 3];
            for (&i, id) in triangle.iter().zip(&mut ids) {
                let index = (i as usize).checked_add_signed(mesh.base_vertex as isize)
                    .ok_or("invalid_vertex_base")?;
                *id = vertices.get(index).ok_or("invalid_vertex")?.tag & 0xffff;
            }
            let material = ids[0];
            if ids[1] != material || ids[2] != material {
                return Err("mixed_triangle_material");
            }
            if !counts.contains_key(&material) && counts.len() == MATERIAL_ROWS {
                return Err("material_row_budget");
            }
            counts.entry(material).or_default()[kind] += 3;
        }
    }
    let mut out = Vec::new();
    for (id,refs) in counts {
        let m = materials.get(id as usize).ok_or("invalid_material")?;
        if !m.base.iter().chain(&m.emissive).chain(&m.params).all(|v| v.is_finite())
            || !m.rough_flatten.is_finite() || !m.thin_absorption.is_finite()
        {
            return Err("nonfinite_material");
        }
        if (refs[0] != 0 && m.flags & F_BLEND != 0) || (refs[1] != 0 && m.flags & F_BLEND == 0) {
            return Err("material_blend_range_mismatch");
        }
        let role = vehicles::role_of_flags(m.flags);
        let has = |flag| m.flags & flag != 0;
        out.push(json!({"material":id,"role":role,"role_name":role_name(role),"flags":m.flags,
            "paint":has(M_PAINT),"glass":has(F_GLASS),"blend":has(F_BLEND),"thin_glass":has(F_THIN_GLASS),
            "head":has(M_HEAD),"tail":has(M_TAIL),"brake":has(M_BRAKE),"indicator":has(M_INDICATOR),
            "drl":has(M_DRL),"reverse":has(M_REVERSE),"layer":m.layer,
            "roughness":m.params[0],"metalness":m.params[1],"base":m.base,"emissive":m.emissive,
            "opaque_triangles":refs[0]/3,"blend_triangles":refs[1]/3,
            "opaque_index_refs":refs[0],"blend_index_refs":refs[1]}));
    }
    Ok(out)
}

impl super::AgentRuntime {
    /// The first value stays local for the driver check. Only the second
    /// value is a public receipt, without raw upload or instance bytes.
    #[cfg(unix)]
    pub(crate) fn local_shadow_observation(
        &self, candidate: eo_render::light_shadow::LiveAtlasCandidate,
        renderer: &eo_render::Renderer, ctx: &eo_render::GpuContext, frame: u64, cam: &Camera,
    ) -> (Value, Value) {
        let (atlas, casters) = match candidate.read_with_casters(renderer, ctx, frame as usize) {
            Ok(result) => result,
            Err(e) => {
                let failure = json!({"frame":frame,"status":"read_failed","reason":e.to_string()});
                return (failure.clone(), failure);
            }
        };
        let evidence = self.vehicle_ground.as_ref().filter(|e| e.upload_camera == Some(camera_stamp(cam)));
        let models = self.lib.as_ref().filter(|_| atlas["selected_vehicles"].as_u64().is_some_and(|n| n > 0))
            .map(|l| super::headlamps::uploaded_lamp_models(l)).unwrap_or_default();
        let summary = local_shadow_summary(frame, &atlas, &casters, evidence, &models);
        (atlas, summary)
    }
}

fn shadow_vehicle(rows: &[Row], slot: u64, agent: &GpuAgent) -> Option<Value> {
    let row = rows.iter().find(|r| r.index as u64 == slot)?;
    let source = row.source?;
    if row.upload_matches != 1 || row.matches != 1
        || bytemuck::bytes_of(&row.agent) != bytemuck::bytes_of(agent)
        || !agent.speed.is_finite() || !Vec3::from_array(agent.pos).is_finite()
        || rows.iter().filter_map(|r| r.source).filter(|s| s.id == source.id && s.kind == source.kind).count() != 1
    {
        return None;
    }
    Some(json!({"kind":source.kind,"key":format!("{:016x}",source.id),"upload_slot":slot,
        "model":agent.model,"position_m":agent.pos,"speed_m_s":agent.speed}))
}

fn local_shadow_summary(
    frame: u64, atlas: &Value, casters: &[eo_render::light_shadow::AtlasCaster],
    evidence: Option<&Evidence>, models: &[GpuModel],
) -> Value {
    let unavailable = |reason| json!({"frame":frame,"status":"unavailable","reason":reason});
    if atlas["frame"].as_u64() != Some(frame) { return unavailable("atlas_frame_mismatch"); }
    if atlas["status"] != "measured" {
        return json!({"frame":frame,"status":atlas["status"],"reason":atlas["reason"]});
    }
    let Some(tiles) = atlas["tiles"].as_array() else { return unavailable("missing_tiles"); };
    let rows = evidence.map_or(&[][..], |e| e.rows.as_slice());
    let mut maps = Vec::new();
    let mut linked = 0;
    let mut owners = 0;
    let mut matched = 0;
    for tile in tiles {
        let Some(id) = tile["tile"].as_u64() else { return unavailable("missing_tile_id"); };
        let beam = tile["class"] == "headlight";
        let selected = beam || atlas["selected_lamps"].as_array().is_some_and(|lamps|
            lamps.iter().any(|lamp| lamp["selected_tile"].as_u64() == Some(id)));
        let has_depth = tile["nonclear_texels"].as_u64().is_some_and(|n| n > 0);
        let assigned = selected && has_depth && atlas["map_assignments_enabled"] == true
            && tile["clustered_assignments"].as_u64().is_some_and(|n| n > 0);
        if assigned { linked += 1; }
        let mut vehicle = Value::Null;
        let mut rejection = Value::Null;
        if beam {
            let winner = tile["vehicle"].as_u64().and_then(|slot| rows.iter().find(|r| r.index as u64 == slot))
                .and_then(|row| Some((row, models.get(row.agent.model as usize)?)));
            if let Some((row, model)) = winner {
                // Recheck the winner's bytes, beam origins, cluster membership
                // and positive current depth, exactly as for the driver.
                let join = headlamp_join(row, model, frame, Some(atlas));
                if assigned && join["status"] == "measured_selected" && join["tile"] == tile["tile"] {
                    if let Some(identity) = shadow_vehicle(rows, row.index as u64, &row.agent) {
                        vehicle = identity;
                        owners += 1;
                    } else { rejection = json!("ambiguous_vehicle_source"); }
                } else {
                    rejection = join.get("reason").cloned().unwrap_or_else(|| json!("unlinked_winner"));
                }
            } else { rejection = json!("outside_current_vehicle_sample"); }
        }
        let vehicles: Vec<_> = casters.iter().filter(|c| c.tile as u64 == id)
            .filter_map(|c| shadow_vehicle(rows, c.slot.into(), &c.agent)).collect();
        matched += vehicles.len();
        maps.push(json!({
            "tile":id,"class":tile["class"],"origin_m":tile["origin_m"],"selected":selected,
            "redrawn":tile["redrawn"],"clustered_assignments":tile["clustered_assignments"],
            "linked_with_depth":assigned,"nonclear_texels":tile["nonclear_texels"],
            "axial_depth_m":tile["axial_depth_m"],"depth_checksum":tile["depth_checksum"],
            "headlight_owner":vehicle,"owner_rejection":rejection,
            "redraw_casters":tile["redraw_casters"],"vehicle_casters":vehicles,
        }));
    }
    json!({
        "frame":frame,"status":"measured","atlas_sequence":atlas["atlas_sequence"],
        "map_assignments_enabled":atlas["map_assignments_enabled"],"map_commands":atlas["commands"],
        "gather":atlas["gather"],"headlight_candidate_overflow":atlas["headlight_candidate_overflow"],
        "selected_lamp_count":atlas["selected_lamp_count"],"selected_vehicles":atlas["selected_vehicles"],
        "tiles":maps,"linked_tiles_with_depth":linked,"identified_headlights":owners,
        "vehicle_sample_current":evidence.is_some(),"vehicle_sample_size":rows.len(),
        "agent_draws":casters.len(),"identified_vehicle_draws":matched,
        "scope":"Depth combines all casters. Vehicle identities require exact GPU and accepted upload matches in the bounded vehicle sample. Draw records do not prove an individual shadow pixel or receiver lookup."
    })
}

fn headlamp_join(row: &Row, model: &GpuModel, frame: u64, atlas: Option<&Value>) -> Value {
    let unavailable = |reason| json!({"status":"unavailable","reason":reason});
    let Some(atlas) = atlas else { return unavailable("no_atlas_measurement"); };
    if atlas["frame"].as_u64() != Some(frame) { return unavailable("atlas_frame_mismatch"); }
    if atlas["status"] != "measured" {
        return json!({"status":"unavailable","reason":"atlas_not_measured","atlas_status":atlas["status"]});
    }
    let Some(map_enabled) = atlas["map_assignments_enabled"].as_bool() else {
        return unavailable("missing_atlas_map_enable");
    };
    if !map_enabled { return unavailable("headlight_maps_disabled"); }
    if atlas["atlas_sequence"].as_u64().is_none()
        || atlas["tile_px"].as_u64() != Some(eo_render::light_shadow::TILE_PX as u64)
    {
        return unavailable("invalid_atlas_layout_or_sequence");
    }
    if atlas["gather"]["overflow"].as_u64() != Some(0) {
        return unavailable("gather_overflow_or_unknown");
    }
    if atlas["headlight_candidate_overflow"].as_u64() != Some(0) {
        return unavailable("headlight_candidate_overflow_or_unknown");
    }
    for list in ["headlight_city", "headlight_props", "headlight_agents", "headlight_grove"] {
        if atlas["commands"][list]["overflow"].as_u64() != Some(0) {
            return unavailable("headlight_caster_overflow_or_unknown");
        }
    }
    let Some(pairs) = atlas["headlamp_pairs"].as_array().filter(|p|
        p.len() <= eo_render::light_shadow::MAX_HEADLIGHTS as usize
        && atlas["selected_vehicles"].as_u64() == Some(p.len() as u64))
    else { return unavailable("invalid_atlas_winners"); };
    let Some(tiles) = atlas["tiles"].as_array().filter(|t| t.len() <= 64) else {
        return unavailable("invalid_tiles");
    };
    if atlas["headlight_redraws"].as_u64() != Some(pairs.len() as u64)
        || !atlas["headlight_candidates"].as_u64().is_some_and(|n| n >= pairs.len() as u64)
        || tiles.iter().filter(|t| t["class"] == "headlight").count() != pairs.len()
        || pairs.iter().any(|p| p["vehicle"].as_u64().is_none() || p["tile"].as_u64().is_none())
    {
        return unavailable("inconsistent_atlas_winners");
    }
    let selected = |p: &&Value| p["vehicle"].as_u64() == Some(row.index as u64);
    let mut matches = pairs.iter().filter(selected);
    let Some(pair) = matches.next() else {
        return json!({"status":"measured_not_selected","atlas_sequence":atlas["atlas_sequence"],
            "headlight_candidates":atlas["headlight_candidates"],"selected_vehicles":pairs.len(),
            "map_assignments_enabled":map_enabled});
    };
    if matches.next().is_some() { return unavailable("duplicate_player_winner"); }
    let Ok(words) = serde_json::from_value::<[u32;16]>(pair["agent_words"].clone()) else {
        return unavailable("missing_winner_instance");
    };
    if bytemuck::bytes_of(&row.agent) != bytemuck::cast_slice::<u32,u8>(&words) {
        return unavailable("winner_upload_mismatch");
    }
    let Some(tile_id) = pair["tile"].as_u64() else { return unavailable("invalid_headlight_tile"); };
    if pairs.iter().filter(|p| p["tile"].as_u64() == Some(tile_id)).count() != 1 {
        return unavailable("duplicate_headlight_tile");
    }
    if row.agent.flags & eo_render::agents::FLAG_PARKED != 0
        || (row.agent.flags == 2 && row.agent.speed == 0. && row.agent.anim == 0.)
    {
        return unavailable("suppressed_headlight_winner");
    }
    let mut tiles = tiles.iter().filter(|t| t["tile"].as_u64() == Some(tile_id));
    let Some(tile) = tiles.next() else { return unavailable("missing_headlight_tile"); };
    if tiles.next().is_some() || tile["class"] != "headlight"
        || tile["vehicle"].as_u64() != Some(row.index as u64) || tile["redrawn"] != true {
        return unavailable("tile_winner_mismatch");
    }
    let Ok(heads) = serde_json::from_value::<[[f32;3];2]>(pair["positions_m"].clone()) else {
        return unavailable("invalid_beam_origins");
    };
    let Ok(axis) = serde_json::from_value::<[f32;3]>(tile["axis"].clone()) else {
        return unavailable("invalid_beam_axis");
    };
    if !super::headlamps::matches_tile(&row.agent,model,heads,axis) {
        return unavailable("beam_pose_mismatch");
    }
    let Some(members) = tile["slot_assignments"].as_array() else { return unavailable("missing_tile_members"); };
    let (Some(gathered), Some(assigned), Some(clustered)) = (
        pair["gathered_beams"].as_u64(), pair["assigned_beams"].as_u64(), pair["clustered_assignments"].as_u64(),
    ) else { return unavailable("missing_beam_counts"); };
    if gathered != 2 || assigned != 2 || members.len() != 2 {
        return unavailable("incomplete_or_ambiguous_beam_pair");
    }
    if clustered != 2 || tile["clustered_assignments"].as_u64() != Some(clustered) {
        return unavailable("missing_beam_cluster_link");
    }
    let mut seen = [false; 2];
    for member in members {
        let Some(side) = member["beam_index_in_pair"].as_u64().filter(|i| *i < 2) else {
            return unavailable("invalid_beam_side");
        };
        let side = side as usize;
        if std::mem::replace(&mut seen[side], true) {
            return unavailable("duplicate_beam_side");
        }
        if member["kind"].as_u64() != Some(1) || member["type"] != "low_beam"
            || !member["cluster_memberships"].as_u64().is_some_and(|n| n > 0)
        {
            return unavailable("invalid_or_unclustered_low_beam");
        }
        let Ok(pos) = serde_json::from_value::<[f32;3]>(member["source_m"].clone()) else {
            return unavailable("missing_beam_source");
        };
        // The atlas uses the first selected origin within one millimetre.
        // A coincident second origin cannot establish unique ownership.
        let pos = Vec3::from_array(pos);
        let near = |p| pos.distance(Vec3::from_array(p)) < 1e-3;
        if !near(heads[side]) { return unavailable("beam_source_mismatch"); }
        if near(heads[1 - side]) { return unavailable("ambiguous_beam_source"); }
        for other in pairs.iter().filter(|p| p["tile"].as_u64() != Some(tile_id)) {
            let Ok(origins) = serde_json::from_value::<[[f32;3];2]>(other["positions_m"].clone()) else {
                return unavailable("invalid_competing_origins");
            };
            if origins.into_iter().any(near) { return unavailable("ambiguous_beam_source"); }
        }
    }
    let max_texels = u64::from(eo_render::light_shadow::TILE_PX).pow(2);
    if !tile["nonclear_texels"].as_u64().is_some_and(|n| (1..=max_texels).contains(&n))
        || !tile["depth_checksum"].as_u64().is_some_and(|n| n <= u32::MAX as u64)
    {
        return unavailable("missing_or_invalid_headlight_depth");
    }
    if !["city", "props", "agents", "grove"].iter().any(|&class| {
        let caster = &tile["redraw_casters"][class];
        caster["records"].as_u64().is_some_and(|n| n > 0)
            && caster["triangles"].as_u64().is_some_and(|n| n > 0)
    }) {
        return unavailable("no_headlight_redraw_casters");
    }
    json!({"status":"measured_selected","atlas_sequence":atlas["atlas_sequence"],
        "map_assignments_enabled":map_enabled,"tile":tile_id,
        "beam_positions_m":heads,"axis":axis,"redrawn":true,
        "gathered_beams":gathered,"assigned_beams":assigned,
        "clustered_assignments":clustered,"member_count":members.len(),
        "members":members,"member_samples_truncated":false,
        "redraw_casters":tile["redraw_casters"],"nonclear_texels":tile["nonclear_texels"],
        "depth_checksum":tile["depth_checksum"],"near_far_m":tile["near_far_m"],
        "scope":"Current upload and redrawn local map with two clustered low beams matched by origin within 1 mm among selected pairs. Combined depth does not identify a caster or prove receiver lookup, lamp visibility or optical effect."})
}

fn project(vp: &glam::Mat4, eye: Vec3, size: [u32; 2], point: Vec3) -> Option<Value> {
    let clip = *vp * (point - eye).extend(1.);
    if !clip.is_finite() || clip.w <= 0. { return None; }
    let ndc = clip.truncate() / clip.w;
    if !ndc.is_finite() { return None; }
    let pixel = [(ndc.x * 0.5 + 0.5) * size[0] as f32, (0.5 - ndc.y * 0.5) * size[1] as f32];
    Some(json!({"pixel":pixel,"reversed_depth":ndc.z,"camera_depth_m":clip.w,
        "in_view":ndc.x.abs() <= 1. && ndc.y.abs() <= 1. && (0. ..=1.).contains(&ndc.z)}))
}

fn four_wheel_pivots(model: &GpuModel) -> Option<[Vec3; 4]> {
    let pivots = model.wheel.map(|p| Vec3::new(p[0], p[1], p[2]));
    // An absent cooked pivot is replaced by zero in Library::vehicle. Four
    // actual positions spanning two axles are required for this car receipt.
    if pivots.iter().any(|p| !p.is_finite() || *p == Vec3::ZERO)
        || pivots.iter().enumerate().any(|(i, p)| pivots[..i].iter().any(|q| p.distance_squared(*q) <= 1e-6))
        || (pivots[0].x - pivots[1].x).abs() <= 1e-3
        || (pivots[2].x - pivots[3].x).abs() <= 1e-3
        || ((pivots[0].z + pivots[1].z - pivots[2].z - pivots[3].z) * 0.5).abs() <= 1e-3
    {
        return None;
    }
    Some(pivots)
}

fn radial_down(axle: Vec3) -> Option<Vec3> {
    if !axle.is_finite() { return None; }
    let down = -Vec3::Y - axle * (-Vec3::Y).dot(axle);
    // A near-vertical axle makes the lowest radial direction ill-conditioned.
    // Its tire width/contact patch cannot be inferred from the radius alone.
    (down.length_squared() > 1e-4).then(|| down.normalize())
}

// The authored wheel pivots and circular tire radius estimate the tread's
// lowest radial point; tire width and deformation are not measured here.
fn wheel_rows(agent: &GpuAgent, model: &GpuModel, vp: &glam::Mat4, eye: Vec3, size: [u32; 2], cw: &CollisionWorld) -> Option<Vec<Value>> {
    let radius = model.wheel_radius * agent.scale;
    if radius <= 0. || !radius.is_finite() { return None; }
    let pivots = four_wheel_pivots(model)?;
    let rotation = Quat::from_array(agent.rot);
    if !rotation.is_finite() || (rotation.length_squared() - 1.).abs() > 1e-3 || !agent.steer.is_finite() {
        return None;
    }
    let mut rows = Vec::with_capacity(4);
    for (i, p) in pivots.into_iter().enumerate() {
        let center = Vec3::from(agent.pos) + rotation * (p * agent.scale);
        if !center.is_finite() { return None; }
        let steer = if i < 2 { Quat::from_rotation_y(agent.steer) } else { Quat::IDENTITY };
        let axle = rotation * (steer * Vec3::X);
        let down = radial_down(axle)?;
        let rim = center + down * radius;
        if !rim.is_finite() { return None; }
        let r = rim.as_dvec3();
        let ground_y = cw.surface_below(r.x, r.z, r.y + 0.30);
        let ground = glam::DVec3::new(r.x, ground_y, r.z).as_vec3();
        if !ground.is_finite() { return None; }
        let wheel = WHEELS[i];
        rows.push(json!({
            "wheel":wheel, "pivot_m":center.to_array(),"radius_m":radius,
            "estimated_tread_bottom_m":rim.to_array(),"support_point_m":ground.to_array(),
            "signed_tread_support_gap_m":r.y - ground_y, "support_tile_resident":cw.is_resident(r.x, r.z),
            "pivot_projection":project(vp, eye, size, center),
            "tread_projection":project(vp, eye, size, rim),
            "support_projection":project(vp, eye, size, ground)
        }));
    }
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_witness_requires_finite_signed_manifold_distances() {
        assert_eq!(minimum_distance([]), None);
        assert_eq!(minimum_distance([0.02, 0.001]), Some(0.001));
        assert_eq!(minimum_distance([0.01, -0.01]), Some(-0.01));
        assert_eq!(minimum_distance([0.01, f32::NAN, -0.1]), None);
        assert_eq!(minimum_distance([f32::INFINITY, 0.]), None);
    }

    #[test]
    fn starter_witness_rejects_overflow_and_unmatched_partners() {
        let mut pairs = PairSet { raw: Value::Null, total: PARTNERS,
            invalid: false, parked: [Some(7); PARTNERS] };
        assert_eq!(pairs.verdict(|_| false), "unmatched_vehicle_pair");
        pairs.parked[0] = None;
        assert_eq!(pairs.verdict(|_| true), "unmatched_vehicle_pair");
        pairs.total += 1;
        assert_eq!(pairs.verdict(|_| true), "truncated_pairs");
        pairs.total = 0;
        assert_eq!(pairs.verdict(|_| true), "no_vehicle_pairs_reported");
        pairs.invalid = true;
        assert_eq!(pairs.verdict(|_| true), "invalid_solve_pair");
    }

    #[test]
    fn starter_witness_promoted_parked_hit_requires_live_lease_and_post_fit_solve() {
        use eo_player::{traffic::{TrafficBodies, TrafficPose},
            traffic_contact::{ContactTraffic, TrafficModel, TrafficTarget}};
        struct Flat;
        impl eo_player::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0. }
        }
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(eo_player::BuildingSet::empty()), 1);
        let origin = glam::DVec3::new(32., 0., 32.);
        cw.load_blocking(origin, 40.);
        let mut player = Player::new(origin - glam::DVec3::X * 5., 0.);
        let slot = player.spawn_vehicle(&mut cw, 32., 32., 0.);
        let body = player.vehicles[slot].body.into_raw_parts();
        let min = Vec3::new(-0.95, 0.22, -1.95);
        let max = Vec3::new(0.98, 1.47, 2.04);
        let lease = Arc::new(eo_sim::stalls::ParkedStart {
            stall_id: Some(0xabc), pos: [32., 32.], heading: 0., length: 4., width: 2.,
        });
        let mut e = Evidence::default();
        e.starter_owner = Some((slot, body));
        e.set_spawn_lease(Some(Arc::downgrade(&lease)));
        assert!(player.vehicles[slot].fit_chassis_bounds(&mut cw, min, max));
        let before = player.ticks;
        e.note_fit(slot, 0, &player.vehicles[slot], before);
        let authored = GpuAgent { model: 0, pos: [35., 0., 32.], rot: Quat::IDENTITY.to_array(),
            scale: eo_data::groundscale::vehicles() as f32, ..Default::default() };
        let id = super::super::parked_id(&authored);
        let mut bodies = TrafficBodies::default();
        ContactTraffic::sync(&mut cw, &mut bodies, origin, 0., Default::default(), [TrafficTarget {
            model: TrafficModel::Road(eo_player::vehicle::VehicleModel::Sedan), speed: 0., parked: true,
            pose: TrafficPose { id, datum: authored.pos, yaw: 0., pitch: 0.,
                chassis: TrafficChassis::Class { length: 4.85, width: 1.84 } },
        }]);
        // Displace the promoted body into the fitted starter. Its printed identity
        // must still be the authored datum key, never the reservation stall ID.
        let handle = cw.physics.colliders.iter().find_map(|(h, c)| {
            (cw.contact_traffic.driver_of(h)?.0 == id).then(|| c.parent()).flatten()
        }).unwrap();
        let at = cw.physics.bodies[handle].translation();
        let shifted = [33.4, at.y, at.z];
        cw.physics.bodies[handle].set_translation(shifted.into(), true);
        player.fixed_step(&mut cw, &Default::default());
        let mut lib = Library::default();
        lib.models.push(GpuModel { class: CLASS_VEHICLE, ..Default::default() });
        let lib = Arc::new(lib);
        let cam = Camera::new(Vec3::new(32., 2., 42.), 0., -0.15, 16. / 9.);
        let a = GpuAgent { flags: eo_agents::AGENT_PLAYER,
            pos: player.drawn_vehicle_datum(slot, &cw).as_vec3().to_array(),
            rot: player.drawn_vehicle_pose(slot, &cw).1.to_array().map(|x| x as f32), ..authored };
        let poses: TrafficPoses = cw.contact_traffic.poses_at(&cw, player.step_alpha())
            .map(|(id,p,r,s)| (id,(p,r,s))).collect();
        let (pos, rot, speed) = poses[&id];
        assert_ne!(pos, authored.pos);
        let parked = GpuAgent { pos, rot, speed, ..authored };
        let list = [a, parked];
        let owned = [(eo_player::damage::PLAYER_KEY | slot as u64, 0, 0)];
        let sources = Sources {
            base: &[], moving: &[], parked: std::slice::from_ref(&authored),
            extras: &list[..1], owned: &owned, physical: &poses,
        };
        let mesh = [Some(TrafficChassis::Mesh { min, max, wheels:[[0.; 2]; 4], wheel_radius:0.34, cabin: None })];
        e.capture(&list, &lib, &cam, sources);
        e.capture_starter(&list, list.len(), &lib, &cam, sources, Some(0), &mesh);
        let read = |e: &Evidence, start: u64, active: bool| {
            e.report_at(&lib, &cam, [1920, 1080], &cw, &player, StarterFrame {
                solve: Some((start, player.ticks)), upload_tick: player.ticks,
                reservation: active.then(|| (Arc::downgrade(&lease), slot, body)),
            })["starter"].clone()
        };
        let hit = read(&e, before, true);
        assert_eq!(hit["reservation"]["active_stall_id_hex"], "0000000000000abc");
        let live = &hit["physical_current"];
        assert_eq!(live["ticks_since_fit"], 1);
        assert_eq!(live["last_solve"]["vehicle_pairs"][0]["id_hex"], format!("{id:016x}"));
        assert_eq!(live["contact_verdict"], "matched_parked_contacts", "{hit}");
        assert_eq!(hit["neighbors"][0]["physics_upload_match"], true);
        let pair = &live["last_solve"]["vehicle_pairs"][0];
        assert_eq!(pair["manifold_penetrating"], true);
        assert!(pair["solver_min_dist_m"].as_f64().unwrap() < 0.);
        let other_lease = Arc::new(eo_sim::stalls::ParkedStart {
            stall_id: Some(0xabc), pos: [32., 32.], heading: 0., length: 4., width: 2.,
        });
        e.set_spawn_lease(Some(Arc::downgrade(&other_lease)));
        assert_eq!(read(&e, before, true)["physical_current"]["contact_verdict"], "inactive_reservation");
        e.set_spawn_lease(None);
        let original = read(&e, before, false);
        assert_eq!(original["identity"], "original_starter_at_spawn");
        assert_eq!(original["reservation"]["at_start"], false);
        assert_eq!(original["physical_current"]["contact_verdict"], "matched_parked_contacts");
        e.starter_owner = None;
        assert_eq!(read(&e, before, false)["physical_current"]["contact_verdict"], "unconfirmed_starter");
        e.starter_owner = Some((slot, body));
        e.set_spawn_lease(Some(Arc::downgrade(&lease)));
        let released = read(&e, before, false);
        assert!(released["reservation"]["active_stall_id_hex"].is_null());
        assert_eq!(released["physical_current"]["contact_verdict"], "inactive_reservation");
        assert_eq!(read(&e, player.ticks, true)["physical_current"]["contact_verdict"],
            "no_current_post_fit_solve");
        e.capture_starter(&list[..1], list.len(), &lib, &cam, sources, Some(0), &mesh);
        assert_eq!(read(&e, before, true)["physical_current"]["contact_verdict"], "unmatched_vehicle_pair");
        let mut stale_poses = poses.clone();
        let mut stale_car = parked;
        stale_car.pos[0] += 0.5;
        stale_poses.insert(id, (stale_car.pos, rot, speed));
        e.capture_starter(&[a, stale_car], 2, &lib, &cam, Sources { physical: &stale_poses, ..sources },
            Some(0), &mesh);
        let wrong_parked = read(&e, before, true);
        assert_eq!(wrong_parked["neighbors"][0]["upload_index"], 1);
        assert_eq!(wrong_parked["neighbors"][0]["physics_upload_match"], false);
        assert_eq!(wrong_parked["physical_current"]["contact_verdict"], "unmatched_vehicle_pair");
        let other = GpuAgent { pos: [32.25, 0., 32.], ..a };
        let changed = [other, parked];
        e.capture_starter(&changed, changed.len(), &lib, &cam, Sources { extras: &changed[..1], ..sources },
            Some(0), &mesh);
        let stale = read(&e, before, true);
        assert_eq!(stale["status"], "accepted_cpu_upload");
        assert_eq!(stale["physical_current"]["contact_verdict"], "stale_starter_upload");
        e.capture_starter(&list, list.len(), &lib, &cam, sources, Some(0), &mesh);
        e.note_fit(slot, 0, &player.vehicles[slot], player.ticks);
        assert_eq!(read(&e, before, true)["physical_current"]["contact_verdict"],
            "no_current_post_fit_solve");

        // Move the same promoted parked car away, solve again, and upload both
        // bodies from this step. No solver pair is evidence for this step only.
        let start = player.ticks;
        cw.physics.bodies[handle].set_translation([38., shifted[1], shifted[2]].into(), true);
        player.fixed_step(&mut cw, &Default::default());
        let poses: TrafficPoses = cw.contact_traffic.poses_at(&cw, player.step_alpha())
            .map(|(id,p,r,s)| (id,(p,r,s))).collect();
        let (pos, rot, speed) = poses[&id];
        let list = [GpuAgent {
            pos: player.drawn_vehicle_datum(slot, &cw).as_vec3().to_array(),
            rot: player.drawn_vehicle_pose(slot, &cw).1.to_array().map(|v| v as f32), ..a
        }, GpuAgent { pos, rot, speed, ..authored }];
        let moved = Sources { extras: &list[..1], physical: &poses, ..sources };
        e.capture(&list, &lib, &cam, moved);
        e.capture_starter(&list, list.len(), &lib, &cam, moved, Some(0), &mesh);
        let after = &e.report_at(&lib, &cam, [1920, 1080], &cw, &player, StarterFrame {
            solve: Some((start, player.ticks)), upload_tick: player.ticks,
            reservation: Some((Arc::downgrade(&lease), slot, body)),
        })["starter"];
        assert_eq!(after["neighbors"][0]["physics_upload_match"], true);
        assert_eq!(after["physical_current"]["solved_after_fit_this_frame"], true);
        assert_eq!(after["physical_current"]["contact_verdict"], "no_vehicle_pairs_reported");
    }

    #[test]
    fn starter_witness_follows_fitted_body_outside_cap_and_names_contact() {
        struct Flat;
        impl eo_player::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0. }
        }
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(eo_player::BuildingSet::empty()), 1);
        let origin = glam::DVec3::new(32., 0., 32.);
        cw.load_blocking(origin, 40.);
        let mut player = Player::new(origin - glam::DVec3::X * 5., 0.);
        // Deliberate overlap exercises a real contact with a different owned body.
        let other = player.spawn_vehicle(&mut cw, 33.4, 32., 0.);
        let slot = player.spawn_vehicle(&mut cw, 32., 32., 0.);
        let min = Vec3::new(-0.95, 0.22, -1.95);
        let max = Vec3::new(0.98, 1.47, 2.04);
        assert!(player.vehicles[slot].fit_chassis_bounds(&mut cw, min, max));
        player.fixed_step(&mut cw, &Default::default());
        let mut lib = Library::default();
        lib.models.push(GpuModel { class: CLASS_VEHICLE, ..Default::default() });
        let lib = Arc::new(lib);
        let agent = GpuAgent {
            model: 0, scale: eo_data::groundscale::vehicles() as f32, flags: eo_agents::AGENT_PLAYER,
            pos: player.drawn_vehicle_datum(slot, &cw).as_vec3().to_array(),
            rot: player.drawn_vehicle_pose(slot, &cw).1.to_array().map(|v| v as f32),
            ..Default::default()
        };
        let camera = Camera::new(Vec3::new(32., 2., 25.), 0., -0.15, 16. / 9.);
        let filler = GpuAgent { pos: [32., 0., 15.], flags: 0, ..agent };
        let parked: Vec<_> = (0..NEIGHBORS + 1).map(|i| GpuAgent {
            pos:[34. + i as f32, 0., 32.], flags: 0, ..agent
        }).collect();
        let mut upload = vec![filler; LIMIT];
        upload.push(agent);
        upload.extend_from_slice(&parked);
        let owned = [(eo_player::damage::PLAYER_KEY | slot as u64, 0, 0)];
        let physical = TrafficPoses::default();
        let sources = Sources {
            base:&upload[..LIMIT], moving:&[], parked:&parked, extras:std::slice::from_ref(&agent),
            owned:&owned, physical:&physical,
        };
        let mesh = [Some(TrafficChassis::Mesh { min, max, wheels:[[0.; 2]; 4], wheel_radius:0.34, cabin: None })];
        let mut evidence = Evidence::default();
        let body = player.vehicles[slot].body.into_raw_parts();
        evidence.starter_owner = Some((slot, body));
        evidence.capture(&upload, &lib, &camera, sources);
        assert_eq!(evidence.rows.len(), LIMIT);
        assert!(!evidence.rows.iter().any(|row| row.index == LIMIT));
        evidence.capture_starter(&upload, upload.len(), &lib, &camera, sources, Some(LIMIT), &mesh);
        let read = |e: &Evidence| e.report(&lib, &camera, [1920,1080], &cw, &player)["starter"].clone();
        let sample = read(&evidence);
        assert_eq!(sample["upload_index"], LIMIT);
        assert_eq!(sample["vehicle_index"], slot);
        assert_eq!(sample["datum_in_view"], false);
        let live = &sample["physical_current"];
        assert!(live["fit_max_error_m"].as_f64().unwrap() < 0.00001);
        assert_eq!(live["player_motion"]["drawn_pose_match"], true);
        assert_eq!(live["player_motion"]["controller_wheels"].as_array().unwrap().len(), 4);
        let pair = &live["last_solve"]["vehicle_pairs"][0];
        assert_eq!(pair["kind"], "owned");
        assert_eq!(pair["id_hex"], format!("{:016x}", eo_player::damage::PLAYER_KEY | other as u64));
        assert_eq!(sample["neighbors"].as_array().unwrap().len(), NEIGHBORS);
        assert_eq!(sample["neighbors_truncated"], true);
        assert_eq!(sample["neighbors"][0]["upload_index"], LIMIT + 1);
        assert!(sample["neighbors"][0]["physical_current"].is_null());
        evidence.starter_owner = Some((slot, player.vehicles[other].body.into_raw_parts()));
        assert_eq!(read(&evidence)["reason"], "starter_replaced");
        evidence.starter_owner = None;
        assert_eq!(read(&evidence)["reason"], "no_unique_unleased_candidate");
        evidence.starter_owner = Some((slot, body));
        evidence.capture_starter(&upload[..LIMIT+1], upload.len(), &lib, &camera, sources, Some(LIMIT), &mesh);
        assert!(read(&evidence)["neighbors"][0]["upload_index"].is_null());
        evidence.capture_starter(&upload[..LIMIT], upload.len(), &lib, &camera, sources, Some(LIMIT), &mesh);
        assert_eq!(read(&evidence)["reason"], "driver_upload_truncated");
        evidence.clear();
        assert!(read(&evidence).is_null());
    }

    #[test]
    fn vehicle_receipt_is_bounded_and_does_not_guess_duplicate_ids() {
        let rows: Vec<_> = (0..100).rev().map(|n| GpuAgent {
            pos: [n as f32, 0., 0.], model: 1, rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default()
        }).collect();
        let camera = Camera::new(Vec3::ZERO, 0., 0., 16. / 9.);
        let (mut picked, count) = nearest(&rows, &camera, |model| model == 1);
        assert_eq!(count, 81);
        assert_eq!(picked.len(), LIMIT);
        assert_eq!(picked[0].agent.pos, [0., 0., 0.]);
        assert_eq!(picked[31].agent.pos, [31., 0., 0.]);
        let pose = picked[0].agent;
        let physical = TrafficPoses::new();
        bind(&mut picked, &pose, Source { kind: "parked", id: 7, reference: pose.pos }, &physical);
        assert_eq!(picked[0].source.unwrap().id, 7);
        bind(&mut picked, &pose, Source { kind: "regional_traffic", id: 8, reference: pose.pos }, &physical);
        assert!(picked[0].source.is_none());
        assert_eq!(picked[0].matches, 2);
        let duplicate = [pose, pose];
        let (mut picked, _) = nearest(&duplicate, &camera, |_| true);
        bind(&mut picked, &pose, Source { kind: "parked", id: 7, reference: pose.pos }, &physical);
        assert!(picked.iter().all(|row| row.upload_matches == 2 && row.matches == 1 && row.source.is_none()));
    }

    #[test]
    fn vehicle_receipt_rejects_missing_pivots_and_ill_conditioned_axles() {
        let mut model = GpuModel { wheel_radius: 0.3, wheel: [
            [-0.8,0.3,1.4,0.], [0.8,0.3,1.4,0.],
            [-0.8,0.3,-1.4,0.], [0.8,0.3,-1.4,0.],
        ], ..Default::default() };
        assert!(four_wheel_pivots(&model).is_some());
        model.wheel[2] = [0.; 4];
        assert!(four_wheel_pivots(&model).is_none());
        model.wheel[2] = model.wheel[0];
        assert!(four_wheel_pivots(&model).is_none());
        assert_eq!(radial_down(Vec3::X), Some(-Vec3::Y));
        assert!(radial_down(Vec3::Y).is_none());
        assert!(radial_down(Vec3::new(0.001, 1., 0.).normalize()).is_none());
    }

    #[test]
    fn vehicle_receipt_keeps_projected_datums_and_rejects_network_ids() {
        let camera = Camera::new(Vec3::ZERO, 0., 0., 16. / 9.);
        let mut vehicles = vec![GpuAgent { pos: [0., 0., 1.], scale: 1., ..Default::default() }; 40];
        vehicles.push(GpuAgent { pos: [0., 0., -10.], scale: 1., ..Default::default() });
        let (mut picked, count) = nearest(&vehicles, &camera, |_| true);
        assert_eq!((picked.len(), count, picked[0].index), (LIMIT, 41, 40));
        let key = eo_player::damage::PLAYER_KEY;
        assert_eq!(player_index(key | 7), Some(7));
        assert_eq!(player_index(u32::MAX as u64), None);
        assert_eq!(player_index(1 << 63 | key), None);
        let pose = vehicles[40];
        let physical = TrafficPoses::new();
        bind(&mut picked, &pose, Source { kind:"unattributed_extra", id:7, reference:pose.pos }, &physical);
        assert!(picked[0].source.is_none());
        bind(&mut picked, &pose, Source { kind:"player_vehicle", id:key, reference:pose.pos }, &physical);
        assert!(picked[0].source.is_none() && picked[0].matches == 2);
    }

    #[test]
    fn vehicle_receipt_motion_preserves_signed_upload_and_distinct_signal_bits() {
        use eo_sim::output as flags;
        let agent = GpuAgent {
            anim: 5.75, speed: -3.25,
            flags: eo_agents::AGENT_PLAYER | eo_agents::AGENT_BLINK_ON
                | u32::from(flags::FLAG_REVERSE | flags::FLAG_TURN_LEFT | flags::FLAG_BRAKING),
            ..Default::default()
        };
        let motion = uploaded_motion(&agent);
        assert_eq!(motion["speed_mps"], -3.25);
        assert_eq!(motion["wheel_spin_rad"], 5.75);
        assert_eq!(motion["brake_flag"], true);
        assert_eq!(motion["reverse_flag"], true);
        assert_eq!(motion["turn_left_flag"], true);
        assert_eq!(motion["turn_right_flag"], false);
        assert_eq!(motion["blink_on_flag"], true);
        assert_eq!(motion["headlamps_flag"], false);
        let other = uploaded_motion(&GpuAgent {
            flags: u32::from(flags::FLAG_HEADLAMPS | flags::FLAG_TURN_RIGHT | flags::FLAG_EMERGENCY_STROBE),
            ..agent
        });
        assert_eq!(other["headlamps_flag"], true);
        assert_eq!(other["turn_right_flag"], true);
        assert_eq!(other["blink_on_flag"], false);
        assert_eq!(other["brake_flag"], false);
        assert_eq!(other["emergency_strobe_flag"], true);
    }

    #[test]
    fn vehicle_receipt_links_the_driver_and_solved_contacts_to_the_accepted_row() {
        use glam::DVec3;
        use std::sync::Arc;

        struct Flat;
        impl eo_player::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0. }
        }
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(eo_player::BuildingSet::empty()), 1);
        let origin = DVec3::new(32., 0., 32.);
        cw.load_blocking(origin, 40.);
        let mut player = Player::new(origin - DVec3::X * 5., 0.);
        let starter = player.spawn_vehicle(&mut cw, 42., 32., 0.);
        let driven = player.spawn_vehicle(&mut cw, 32., 32., 0.);
        player.enter_vehicle(driven);
        for _ in 0..75 {
            player.fixed_step(&mut cw, &Default::default());
        }
        let mut lib = Library::default();
        // A model without authored wheel pivots still has real controller hits.
        lib.models.push(GpuModel { class: CLASS_VEHICLE, ..Default::default() });
        let lib = Arc::new(lib);
        let mut agent = GpuAgent {
            model: 0, scale: 1., flags: eo_agents::AGENT_PLAYER, anim: 0.25,
            pos: player.drawn_vehicle_datum(driven, &cw).as_vec3().to_array(),
            rot: player.drawn_vehicle_pose(driven, &cw).1.to_array().map(|v| v as f32),
            ..Default::default()
        };
        let camera = Camera::new(Vec3::new(32., 2., 42.), 0., -0.15, 16. / 9.);
        let mut evidence = Evidence::default();
        let key = eo_player::damage::PLAYER_KEY + driven as u64;
        let sample = |evidence: &mut Evidence, player: &Player, row: GpuAgent, id: u64| {
            evidence.clear();
            evidence.capture(&[row], &lib, &camera, Sources {
                base: &[], moving: &[], parked: &[], extras: &[row],
                owned: &[(id, 0, row.model)], physical: &TrafficPoses::default(),
            });
            evidence.report(&lib, &camera, [1920, 1080], &cw, player)
        };
        let result = sample(&mut evidence, &player, agent, key);
        assert_eq!(result["post_upload_player_tick"], player.ticks);
        let car = &result["cars"][0];
        assert_eq!(car["uploaded_motion"]["wheel_spin_rad"], 0.25);
        assert!(car["wheels"].is_null());
        let physical = &car["physical_current"];
        assert_eq!(physical["wheels_in_contact"], 4);
        let motion = &physical["player_motion"];
        assert_eq!(motion["vehicle_index"], driven);
        assert_eq!(motion["active_driver"], true);
        assert_eq!(motion["drawn_pose_match"], true);
        for (i, label) in WHEELS.iter().enumerate() {
            let wheel = &motion["controller_wheels"][i];
            assert_eq!(wheel["wheel"], *label);
            assert_eq!(wheel["hit"], true);
            assert_eq!(wheel["contact"]["tile_resident"], true);
            assert!(wheel["contact"]["normal"][1].as_f64().unwrap() > 0.99);
            assert_eq!(wheel["contact"]["projection"]["in_view"], true);
        }
        let make_proof = |row: GpuAgent| {
            let mut proof = Evidence::default();
            let upload = [row];
            let physical = TrafficPoses::default();
            let owned = [(key, 0, row.model)];
            let sources = Sources {
                base: &[], moving: &[], parked: &[], extras: &upload, owned: &owned, physical: &physical,
            };
            proof.capture(&upload, &lib, &camera, sources);
            proof.capture_player_proof(&upload, &lib, &camera, sources, 27, driven, Some(0));
            proof
        };
        let report = |proof: &Evidence, player: &Player, frame| {
            proof.player_proof(&lib, frame, &camera, [1920, 1080], &cw, player, None)
        };
        let mut proof = make_proof(agent);
        let joined = report(&proof, &player, 27);
        assert_eq!(joined["status"], "upload_joined");
        assert_eq!(joined["extras_start"], 0);
        assert_eq!(joined["driver_extra_index"], 0);
        assert_eq!(joined["headlamp_map"]["reason"], "no_atlas_measurement");
        assert_eq!(report(&proof, &player, 28)["reason"], "frame_camera_or_library_mismatch");
        let other_camera = Camera::new(camera.eye, 0.01, -0.15, 16. / 9.);
        let shifted = proof.player_proof(&lib, 27, &other_camera, [1920, 1080], &cw, &player, None);
        assert_eq!(shifted["reason"], "frame_camera_or_library_mismatch");
        let mut stale = agent;
        stale.pos[0] += 1.;
        assert_eq!(report(&make_proof(stale), &player, 27)["reason"], "controller_pose_mismatch");
        // Equal player flag, different driver. A stale datum also fails its
        // own pose check independently of the player's current mode.
        player.enter_vehicle(starter);
        assert_eq!(report(&proof, &player, 27)["reason"], "driver_changed");
        proof.capture(&[], &lib, &camera, Sources {
            base: &[], moving: &[], parked: &[], extras: &[], owned: &[], physical: &TrafficPoses::default(),
        });
        assert_eq!(report(&proof, &player, 27)["reason"], "no_current_armed_player_upload");
        agent.pos[0] += 1.;
        let old = sample(&mut evidence, &player, agent, key);
        let motion = &old["cars"][0]["physical_current"]["player_motion"];
        assert_eq!(motion["active_driver"], false);
        assert_eq!(motion["drawn_pose_match"], false);
        let unknown = sample(&mut evidence, &player, agent, 7);
        assert!(unknown["cars"][0]["physical_current"].is_null());
        evidence.clear();
        let empty = evidence.report(&lib, &camera, [1920, 1080], &cw, &player);
        assert_eq!(empty["upload_recorded"], false);
        assert!(empty["cars"].as_array().unwrap().is_empty());
    }

    #[test]
    fn vehicle_receipt_projects_contact_at_actual_depth() {
        let cam = Camera::new(Vec3::new(1000., 2., -1000.), 0., 0., 16. / 9.);
        let vp = cam.view_proj_rel();
        let size = [1920, 1080];
        let near = project(&vp, cam.eye, size, cam.eye + Vec3::new(0., -1., -5.)).unwrap();
        let far = project(&vp, cam.eye, size, cam.eye + Vec3::new(0., -1., -15.)).unwrap();
        assert!(near["pixel"][1].as_f64().unwrap() > far["pixel"][1].as_f64().unwrap());
        assert_eq!(near["camera_depth_m"].as_f64().unwrap(), 5.);
        assert_eq!(far["camera_depth_m"].as_f64().unwrap(), 15.);
        assert!(project(&vp, cam.eye, size, cam.eye + Vec3::Z).is_none());
    }
}


#[cfg(test)]
mod player_car_proof_tests {
    use super::*;
    use eo_agents::{AgentMaterial, AgentVertex, GpuMesh, F_GLASS, F_BLEND, M_PAINT};

    #[test]
    fn car_driver_slot_cannot_relabel_an_earlier_pose_or_changed_upload() {
        let extra = GpuAgent { model:7, scale:1., flags:eo_agents::AGENT_PLAYER, ..Default::default() };
        let base = GpuAgent::default();
        let slot = |list: &[GpuAgent], start, offset| driver_upload_slot(list, start, offset, &extra);
        assert_eq!(slot(&[base, base, extra], Some(1), 1), Ok(2));
        assert_eq!(slot(&[extra], None, 0), Err("missing_driver_extra_prefix"));
        assert_eq!(slot(&[extra], Some(usize::MAX), 1), Err("driver_slot_overflow"));
        assert_eq!(slot(&[extra, base], Some(1), 1), Err("driver_upload_truncated"));
        assert_eq!(slot(&[extra, base], Some(1), 0), Err("driver_slot_payload_mismatch"));
        assert_eq!(slot(&[extra, extra], Some(1), 0), Err("duplicate_driver_upload"));
        let changed = GpuAgent { steer:0.02, ..extra };
        assert_eq!(slot(&[changed], Some(0), 0), Err("driver_slot_payload_mismatch"));
        let suppressed = GpuAgent { flags:extra.flags | eo_render::agents::FLAG_PARKED, ..extra };
        assert_eq!(slot(&[suppressed], Some(0), 0), Ok(0));
    }

    #[test]
    fn car_cooked_material_ranges_join_signed_base_and_roles() {
        let mut vertices = [AgentVertex::default(); 6];
        for v in &mut vertices[3..] { v.tag = 1; }
        let materials = [
            AgentMaterial { flags:M_PAINT, ..Default::default() },
            AgentMaterial { flags:F_GLASS|F_BLEND|(eo_agents::vehicles::ROLE_GLASS<<eo_agents::vehicles::M_ROLE_SHIFT),
                            ..Default::default() },
        ];
        let mesh = GpuMesh { first_index:0,index_count:3,glass_first:3,glass_count:3,
                             base_vertex:-1,..Default::default() };
        let mut budget = 6;
        let rows = mesh_material_rows(&mesh,&[1,2,3,4,5,6],&vertices,&materials,&mut budget).unwrap();
        assert_eq!(budget,0);
        assert_eq!(rows.len(),2);
        assert_eq!(rows[0]["paint"],true);
        assert_eq!(rows[0]["opaque_index_refs"],3);
        assert_eq!(rows[1]["glass"],true);
        assert_eq!(rows[1]["role_name"],"glass");
        assert_eq!(rows[1]["blend_index_refs"],3);
        assert!(matches!(mesh_material_rows(&mesh,&[0,2,3,4,5,6],&vertices,&materials,&mut 6),
                         Err("invalid_vertex_base")));
        assert!(matches!(mesh_material_rows(&mesh,&[1,2,3,4,5,6],&vertices,&materials,&mut 5),
                         Err("material_index_budget")));
        assert_eq!(rows[0]["opaque_triangles"], 1);
        assert_eq!(rows[1]["blend_triangles"], 1);
        let error = |mesh: &GpuMesh, indices: &[u32]| {
            mesh_material_rows(mesh, indices, &vertices, &materials, &mut 6).unwrap_err()
        };
        assert_eq!(error(&GpuMesh::default(), &[]), "empty_body_ranges");
        assert_eq!(error(&GpuMesh { glass_first:2,..mesh }, &[1,2,3,4,5,6]), "overlapping_material_ranges");
        assert_eq!(error(&mesh, &[1,2,4,4,5,6]), "mixed_triangle_material");
        assert_eq!(error(&mesh, &[4,5,6,1,2,3]), "material_blend_range_mismatch");

        // The first triangle beyond the material-row budget invalidates
        // the whole mesh instead of yielding a truncated role inventory.
        let mut many_vertices = Vec::new();
        for tag in 0..=MATERIAL_ROWS as u32 {
            many_vertices.extend([AgentVertex { tag, ..Default::default() }; 3]);
        }
        let indices: Vec<u32> = (0..many_vertices.len() as u32).collect();
        let many = GpuMesh { index_count: indices.len() as u32, ..Default::default() };
        let many_materials = vec![AgentMaterial::default(); MATERIAL_ROWS + 1];
        let mut budget = indices.len();
        let overflow = mesh_material_rows(&many, &indices, &many_vertices, &many_materials, &mut budget);
        assert_eq!(overflow.unwrap_err(), "material_row_budget");
    }

    #[test]
    fn local_shadow_receipt_rejects_stale_frames_uploads_and_unlinked_depth() {
        use eo_render::light_shadow::AtlasCaster;
        let agent = GpuAgent { pos:[3.,0.,-4.], speed:4., scale:1., ..Default::default() };
        let mut evidence = Evidence::default();
        evidence.rows.push(Row {
            index:4, agent, distance2:25., datum_in_view:true, matches:1, upload_matches:1, physical_upload:None,
            source:Some(Source {kind:"regional_traffic",id:12,reference:agent.pos}),
        });
        let mut atlas = json!({
            "frame":23,"status":"measured","map_assignments_enabled":true,
            "selected_lamps":[{"selected_tile":16,"static_tile":1}],
            "tiles":[
                {"tile":1,"class":"lamp","nonclear_texels":9,"clustered_assignments":0},
                {"tile":16,"class":"moving_lamp","nonclear_texels":12,"clustered_assignments":1}
            ]
        });
        let casters = [AtlasCaster { tile:16, slot:4, agent }];
        let receipt = |a: &Value, e: &Evidence| local_shadow_summary(23, a, &casters, Some(e), &[]);
        let good = receipt(&atlas, &evidence);
        assert_eq!(good["linked_tiles_with_depth"], 1);
        assert_eq!(good["tiles"][0]["selected"], false);
        assert_eq!(good["tiles"][1]["vehicle_casters"][0]["key"], "000000000000000c");
        assert_eq!(good["identified_vehicle_draws"], 1);
        assert_eq!(local_shadow_summary(24, &atlas, &casters, Some(&evidence), &[])["reason"], "atlas_frame_mismatch");
        evidence.rows[0].agent.speed = 5.;
        assert_eq!(receipt(&atlas, &evidence)["identified_vehicle_draws"], 0);
        evidence.rows[0].agent.speed = 4.;
        evidence.rows[0].matches = 2;
        assert_eq!(receipt(&atlas, &evidence)["identified_vehicle_draws"], 0);
        atlas["tiles"][1]["nonclear_texels"] = json!(0);
        assert_eq!(receipt(&atlas, &evidence)["linked_tiles_with_depth"], 0);
        atlas["tiles"][1]["nonclear_texels"] = json!(12);
        atlas["map_assignments_enabled"] = json!(false);
        assert_eq!(receipt(&atlas, &evidence)["linked_tiles_with_depth"], 0);
        assert_eq!(receipt(&json!({"frame":23,"status":"disabled"}), &evidence)["status"], "disabled");
    }

    #[test]
    fn car_headlamp_proof_rejects_wrong_raw_winner_and_frame() {
        let agent = GpuAgent {model:0,pos:[10.,2.,3.],rot:[0.,0.,0.,1.],scale:1.,
                              color:0xaabbcc,..Default::default()};
        let mut model = GpuModel { class:CLASS_VEHICLE, ..Default::default() };
        model.wheel[0]=[0.8,0.3,1.4,0.];
        let row = Row { index:4,agent,distance2:0.,datum_in_view:true,source:None,
                        matches:1,upload_matches:1,physical_upload:None };
        let words: [u32;16] = bytemuck::cast(agent);
        let mut atlas=json!({
            "frame":19,"status":"measured","atlas_sequence":3,"map_assignments_enabled":true,
            "tile_px":512,"gather":{"overflow":0},"headlight_candidate_overflow":0,
            "headlight_redraws":1,"commands":{
                "headlight_city":{"overflow":0},"headlight_props":{"overflow":0},
                "headlight_agents":{"overflow":0},"headlight_grove":{"overflow":0}
            },
            "selected_vehicles":1,"headlight_candidates":3,"headlamp_pairs":[{
                "tile":16,"vehicle":4,"positions_m":[[10.624,2.58,5.2],[9.376,2.58,5.2]],
                "gathered_beams":2,"assigned_beams":2,"clustered_assignments":2,"agent_words":words
            }],
            "tiles":[{"tile":16,"vehicle":4,"class":"headlight","redrawn":true,"axis":[0.,0.,1.],
                "slot_assignments":[
                    {"kind":1,"type":"low_beam","beam_index_in_pair":1,"cluster_memberships":7,
                        "source_m":[9.376,2.58,5.2]},
                    {"kind":1,"type":"low_beam","beam_index_in_pair":0,"cluster_memberships":1,
                        "source_m":[10.624,2.58,5.2]}
                ],
                "clustered_assignments":2,"nonclear_texels":40,"depth_checksum":213,
                "redraw_casters":{"city":{"records":2,"triangles":30}},"near_far_m":[0.3,100.]}]
        });
        let mut evidence = Evidence::default();
        evidence.rows.push(Row { source:Some(Source {kind:"corridor",id:37,reference:agent.pos}), ..row });
        let checked = |a: &Value| local_shadow_summary(19, a, &[], Some(&evidence), std::slice::from_ref(&model));
        let matched = checked(&atlas);
        assert_eq!(matched["identified_headlights"], 1);
        assert_eq!(matched["tiles"][0]["headlight_owner"]["key"], "0000000000000025");
        assert!(!matched.to_string().contains("agent_words"));
        let mut old = atlas.clone();
        old["headlamp_pairs"][0]["agent_words"][0] = json!(0);
        assert_eq!(checked(&old)["identified_headlights"], 0);
        let result=headlamp_join(&row,&model,19,Some(&atlas));
        assert_eq!(result["status"],"measured_selected");
        assert_eq!(result["clustered_assignments"],2);
        assert!(result.get("agent_words").is_none());
        assert_eq!(headlamp_join(&row,&model,20,Some(&atlas))["reason"],"atlas_frame_mismatch");
        let rejected = |modified: Value, reason: &str| {
            let failure = headlamp_join(&row, &model, 19, Some(&modified));
            assert_eq!(failure["status"], "unavailable");
            assert_eq!(failure["reason"], reason);
        };
        for (path, value, reason) in [
            ("/map_assignments_enabled", json!(false), "headlight_maps_disabled"),
            ("/gather/overflow", json!(1), "gather_overflow_or_unknown"),
            ("/headlight_candidate_overflow", json!(1), "headlight_candidate_overflow_or_unknown"),
            ("/commands/headlight_agents/overflow", json!(1), "headlight_caster_overflow_or_unknown"),
            ("/headlamp_pairs/0/gathered_beams", json!(3), "incomplete_or_ambiguous_beam_pair"),
            ("/tiles/0/slot_assignments/0/beam_index_in_pair", json!(0), "beam_source_mismatch"),
            ("/tiles/0/slot_assignments/1/beam_index_in_pair", json!(1), "duplicate_beam_side"),
            ("/tiles/0/slot_assignments/1/source_m", json!([10.,2.,3.]), "beam_source_mismatch"),
            ("/tiles/0/slot_assignments/1/cluster_memberships", json!(0), "invalid_or_unclustered_low_beam"),
            ("/tiles/0/slot_assignments/1/kind", json!(3), "invalid_or_unclustered_low_beam"),
            ("/tiles/0/nonclear_texels", json!(0), "missing_or_invalid_headlight_depth"),
            ("/tiles/0/redraw_casters", json!({}), "no_headlight_redraw_casters"),
        ] {
            let mut bad = atlas.clone();
            *bad.pointer_mut(path).unwrap() = value;
            rejected(bad, reason);
        }
        let mut ambiguous = atlas.clone();
        ambiguous["selected_vehicles"] = json!(2);
        ambiguous["headlight_redraws"] = json!(2);
        let mut other_pair = atlas["headlamp_pairs"][0].clone();
        let mut other_tile = atlas["tiles"][0].clone();
        for entry in [&mut other_pair, &mut other_tile] {
            entry["tile"] = json!(17);
            entry["vehicle"] = json!(8);
        }
        ambiguous["headlamp_pairs"].as_array_mut().unwrap().push(other_pair);
        ambiguous["tiles"].as_array_mut().unwrap().push(other_tile);
        rejected(ambiguous, "ambiguous_beam_source");
        atlas["headlamp_pairs"][0]["agent_words"][8]=json!(0);
        assert_eq!(headlamp_join(&row,&model,19,Some(&atlas))["reason"],"winner_upload_mismatch");
        atlas["headlamp_pairs"]=json!([]);
        atlas["tiles"]=json!([]);
        atlas["headlight_redraws"]=json!(0);
        atlas["selected_vehicles"]=json!(0);
        assert_eq!(headlamp_join(&row,&model,19,Some(&atlas))["status"],"measured_not_selected");
    }
}
