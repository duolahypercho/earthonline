//! Bounded CPU evidence from vehicle rows accepted by the current upload.
use eo_agents::{GpuAgent, GpuModel, CLASS_VEHICLE};
use eo_agents::feed::{TrafficPoses, VehicleSlot};
use eo_agents::library::Library;
use eo_player::{CollisionWorld, Player};
use eo_player::world::layer;
use eo_render::camera::Camera;
use glam::{Quat, Vec3};
use serde_json::{Value, json};

const LIMIT: usize = 32;
const RADIUS_M: f32 = 80.0;

#[derive(Clone, Copy)]
struct Source {
    kind: &'static str,
    id: u64,
    reference: [f32; 3],
}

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

impl Evidence {
    pub(super) fn clear(&mut self) {
        self.rows.clear();
        self.upload_count = 0;
        self.nearby_vehicle_count = 0;
        self.eye = None;
    }

    pub(super) fn capture(&mut self, list: &[GpuAgent], lib: &Library, cam: &Camera, source: Sources<'_>) {
        let (mut rows, count) = nearest(list, cam, |model| {
            lib.models.get(model as usize).is_some_and(|m| m.class == CLASS_VEHICLE)
        });
        for slot in source.moving {
            if let Some(agent) = source.base.get(slot.index) {
                let kind = if slot.id >> 63 != 0 { "corridor" } else { "regional_traffic" };
                bind(&mut rows, agent, Source { kind, id: slot.id, reference: agent.pos }, source.physical);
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
            bind(&mut rows, &agent, Source { kind: "parked", id, reference: original.pos }, source.physical);
        }
        for &(id, index, model) in source.owned {
            if let Some(agent) = source.extras.get(index).filter(|agent| agent.model == model) {
                let kind = if player_index(id).is_some() { "player_vehicle" } else { "unattributed_extra" };
                bind(&mut rows, agent, Source { kind, id, reference: agent.pos }, source.physical);
            }
        }
        self.rows = rows;
        self.upload_count = list.len();
        self.nearby_vehicle_count = count;
        self.eye = Some(cam.eye);
    }

    pub(super) fn report(&self, lib: &Library, cam: &Camera, viewport: [u32; 2], cw: &CollisionWorld, player: &Player) -> Value {
        let vp = cam.view_proj_rel();
        // Displaced parked cars can retain poses without live bodies. Match
        // only chassis colliders that the contact system names for a selected ID.
        let named_colliders: Vec<_> = if self.rows.is_empty() {
            Vec::new()
        } else { cw.physics.colliders.iter().filter_map(|(handle, collider)| {
            if !collider.collision_groups().memberships.contains(layer::VEHICLE) { return None; }
            let (id, _, _) = cw.contact_traffic.driver_of(handle)?;
            self.rows.iter().any(|row| row.source.is_some_and(|s| s.id == id)).then_some((id, handle))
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
                        "wheels_in_contact":car.wheels_in_contact(), "chassis_contacts":contacts(car.collider)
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
            "upload_recorded":self.eye.is_some(), "capture_eye_m":self.eye.map(|eye| eye.to_array()),
            "projected_eye_m":cam.eye.to_array(), "forward":cam.forward().to_array(), "viewport":viewport,
            "fov_y_deg":cam.fov_y_deg, "upload_count":self.upload_count,
            "nearby_vehicle_count":self.nearby_vehicle_count, "radius_m":RADIUS_M, "limit":LIMIT,
            "cars":cars
        })
    }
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
        let wheel = ["FL","FR","RL","RR"][i];
        rows.push(json!({
            "wheel":wheel, "pivot_m":center.to_array(),"radius_m":radius,
            "estimated_tread_bottom_m":rim.to_array(),"support_point_m":ground.to_array(),
            "signed_tread_support_gap_m":r.y - ground_y,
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
