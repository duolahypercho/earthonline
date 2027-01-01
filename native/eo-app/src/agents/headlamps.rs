//! Join a held local atlas to the simulation publication already checked by
//! check_still_step. No extra simulation receive, draw, map or selection pass.
use super::AgentRuntime;
use eo_agents::{GpuAgent, GpuModel, feed::VehicleSlot};
use eo_sim::{consts::FIXED_STEP_S, output::KIND_WALKER_BASE, world::Frame};
use glam::{Quat, Vec3};
use serde_json::{Value, json};
use std::sync::{Arc, Weak};

// The sequence counter can restart at a cut. The weak reference prevents an
// allocation from being mistaken for its successor without retaining the feed.
type FeedId = Weak<Vec<GpuAgent>>;

const CORRIDOR: u64 = 1 << 63;

#[derive(Clone, Copy)]
struct Body {
    xz: [f32; 2],
    speed: f32,
    heading: f32,
    kind: u16,
    source_step: u64,
    source_time: f64,
}

pub(crate) struct Held {
    publication: Option<u64>,
    step: u64,
    time: f64,
    corridor_step: u64,
    corridor_time: f64,
    bodies: Vec<(u64, Body)>,
}

impl Held {
    pub(crate) fn from_frame(frame: &Frame, publication: Option<u64>) -> Option<Self> {
        let count = frame.regions.iter().try_fold(frame.corridor.len(), |n, r| n.checked_add(r.vehicles.len()))?;
        if count > eo_render::agents::AGENT_CAPACITY as usize { return None; }
        // One bounded allocation. Sort in place and reject repeated keys
        // at lookup without a second buffer or a hash table resize.
        const { assert!(std::mem::size_of::<(u64, Body)>() <= 48); }
        let mut bodies = Vec::with_capacity(count);
        let mut add = |key, body| bodies.push((key, body));
        for (ri, region) in frame.regions.iter().enumerate() {
            let [ox, oz] = region.origin;
            for car in &region.vehicles {
                if car.kind >= KIND_WALKER_BASE { continue; }
                add((ri as u64) << 32 | u64::from(car.id), Body {
                    xz: [(ox + f64::from(car.pos[0])) as f32, (oz + f64::from(car.pos[2])) as f32],
                    speed: car.speed, heading: car.heading, kind: car.kind,
                    source_step: region.step, source_time: region.time,
                });
            }
        }
        for car in &frame.corridor {
            if car.kind >= KIND_WALKER_BASE { continue; }
            add(CORRIDOR | u64::from(car.id), Body {
                xz: [car.pos[0], car.pos[2]], speed: car.speed, heading: car.heading, kind: car.kind,
                source_step: frame.corridor_steps, source_time: frame.corridor_time,
            });
        }
        bodies.sort_unstable_by_key(|&(id, _)| id);
        Some(Self {
            publication, step: frame.steps, time: frame.time,
            corridor_step: frame.corridor_steps, corridor_time: frame.corridor_time, bodies,
        })
    }

    fn same_publication(&self, publication: Option<u64>, steps: usize) -> bool {
        self.publication.is_some() && self.publication == publication
            && self.step == (super::WARMUP_STEPS + steps) as u64
            && (self.time - self.step as f64 * FIXED_STEP_S).abs() <= 1e-6
    }

    fn unique(&self, id: u64) -> Option<Body> {
        let first = self.bodies.partition_point(|&(key, _)| key < id);
        let &(key, body) = self.bodies.get(first)?;
        (key == id && self.bodies.get(first + 1).is_none_or(|&(next, _)| next != id)).then_some(body)
    }

    fn source(&self, id: u64, steps: usize) -> Result<Body, &'static str> {
        let body = self.unique(id).ok_or("no_unique_sim_vehicle")?;
        // Only for sync-capture stills. build_sim_with warms every region
        // with World::step. Corridors start at zero and only World::advance
        // runs them, once per subsequent fixed-duration shot step.
        let (step, time) = if id & CORRIDOR != 0 {
            if self.corridor_step != steps as u64
                || !self.corridor_time.is_finite()
                || (self.corridor_time - self.corridor_step as f64 * FIXED_STEP_S).abs() > 1e-6
            {
                return Err("corridor_clock");
            }
            (self.corridor_step, self.corridor_time)
        } else {
            (self.step, self.time)
        };
        // Region::write_output copies the absolute world time. Comparing
        // the actual copied stamp catches an old stationary pose as well.
        if body.source_step != step || body.source_time != time {
            return Err("body_publication_mismatch");
        }
        Ok(body)
    }
}

fn owner(slots: &[VehicleSlot], index: usize, feed: &[GpuAgent], gpu: &GpuAgent) -> Option<u64> {
    let mut matches = slots.iter().filter(|slot| slot.index == index);
    let id = matches.next()?.id;
    if matches.next().is_some() || slots.iter().filter(|slot| slot.id == id).count() != 1 {
        return None;
    }
    // Compare all 64 bytes. A remapped, interpolated or physically replaced
    // pose that differs from this particular feed publication is unproven.
    if bytemuck::bytes_of(feed.get(index)?) != bytemuck::bytes_of(gpu)
        || (id & CORRIDOR != 0) != (gpu.flags & eo_agents::AGENT_CORRIDOR != 0)
    {
        return None;
    }
    Some(id)
}

fn matches_body(car: Body, gpu: &GpuAgent) -> bool {
    let rotation = Quat::from_array(gpu.rot);
    if !rotation.is_normalized() || !gpu.speed.is_finite() || !Vec3::from_array(gpu.pos).is_finite() {
        return false;
    }
    let f = rotation * Vec3::Z;
    let yaw = f.x.atan2(f.z);
    car.xz == [gpu.pos[0], gpu.pos[2]] && car.speed == gpu.speed
        && f.x.hypot(f.z) > 0.1
        && (yaw - car.heading).sin().abs() < 1e-4 && (yaw - car.heading).cos() > 0.
}

/// Match AgentsGpu's model upload. Only the car-lamps shader variant bakes
/// lens coordinates into the wheels. Other variants use the original wheels.
pub(super) fn uploaded_lamp_models(lib: &eo_agents::library::Library) -> std::borrow::Cow<'_, [GpuModel]> {
    if eo_render::look::shader_features().car_lamps {
        std::borrow::Cow::Owned(lib.models_with_rear_lamps())
    } else {
        std::borrow::Cow::Borrowed(&lib.models)
    }
}

// Independently check the two origins of ls_headlamps and the undipped
// atlas axis. All three must belong to this same resolved draw record.
pub(super) fn matches_tile(agent: &GpuAgent, model: &GpuModel, heads: [[f32; 3]; 2], axis: [f32; 3]) -> bool {
    let rot = Quat::from_array(agent.rot);
    if model.class != eo_agents::CLASS_VEHICLE || !rot.is_normalized() || !agent.scale.is_finite() || agent.scale <= 0. {
        return false;
    }
    let [x, y, z, _] = model.wheel[0];
    let mut lamp = Vec3::new(x.abs() * 0.78, y + 0.28, z + 0.8);
    if lamp.x < 0.2 {
        lamp = Vec3::new(0.62, 0.7, model.center[2] + model.radius * 0.85);
    }
    if let Some(p) = eo_agents::vehicles::head_lamp_place(model) {
        lamp = Vec3::from_array(p);
    }
    let origin = Vec3::from_array(agent.pos);
    let tolerance = 1e-4 + 2. * f32::EPSILON * origin.length();
    if !tolerance.is_finite() { return false; }
    let predicted = |v: Vec3| origin + rot * (v * agent.scale);
    predicted(lamp).distance(heads[0].into()) <= tolerance
        && predicted(Vec3::new(-lamp.x, lamp.y, lamp.z)).distance(heads[1].into()) <= tolerance
        && (rot * Vec3::Z).distance(axis.into()) < 1e-4
}

// Borrow the actual records after convergence. The two publication checks
// bracket that interval. No second call to AsyncSim::latest may drain a post.
#[derive(Clone, Copy)]
struct Published<'a> {
    feed: Option<&'a Arc<Vec<GpuAgent>>>,
    sequence: Option<u64>,
    taken: u64,
    step: u64,
    corridor_step: u64,
    time: f64,
    ordered: bool,
    slots: &'a [VehicleSlot],
    models: &'a [GpuModel],
}

impl AgentRuntime {
    fn current_headlamp_sequence(&self) -> Option<u64> {
        (self.feed.is_some() && self.feed_taken > 0 && self.feed_taken == self.feed_posted
            && !self.remote_mode).then_some(self.feed_taken)
    }

    pub(crate) fn headlamp_publication(&self) -> Option<(u64, FeedId)> {
        Some((self.current_headlamp_sequence()?, Arc::downgrade(self.last.as_ref()?)))
    }

    pub(crate) fn link_headlamps(
        &self, atlas: &mut Value, winning_frame: Option<u64>, steps: usize, held: &Held, before: &FeedId,
    ) {
        // Only the unfiltered prefix keeps the feed's VehicleSlot indices.
        // Extra people, trains and parked vehicles appended to it have no slot.
        let lens = self.on_foot_player.is_none() && self.driver_eye.is_none()
            && self.opts.crowd && !self.opts.npc.any_hero() && eo_landmarks::features::corridor_plaza_arch();
        let ordered = !self.hide_people && self.hide_near.is_empty() && !lens && self.stolen_sim_vehicles.is_empty();
        let lit = self.lib.as_ref().map(|l| uploaded_lamp_models(l)).unwrap_or_default();
        let published = Published {
            feed: self.last.as_ref(), sequence: self.current_headlamp_sequence(), taken: self.feed_taken,
            step: self.last_steps, corridor_step: self.last_corridor_steps, time: self.sim_time,
            ordered, slots: &self.vehicle_slots, models: &lit,
        };
        published.attach(atlas, winning_frame, steps, held, before, |id| self.physical_traffic.contains_key(&id));
    }
}

impl Published<'_> {
    fn attach(
        &self, atlas: &mut Value, winning_frame: Option<u64>, steps: usize, held: &Held,
        before: &FeedId, physical: impl Fn(u64) -> bool,
    ) {
        if atlas["status"] != "measured" { return; }
        let same_frame = winning_frame.is_some_and(|f| f > 0 && atlas["frame"].as_u64() == Some(f));
        let current = same_frame && held.same_publication(self.sequence, steps)
            && self.sequence == Some(self.taken)
            && self.feed.is_some_and(|now| before.ptr_eq(&Arc::downgrade(now)))
            && self.step == held.step && self.corridor_step == held.corridor_step
            && self.time == held.time;
        let Some(pairs) = atlas["headlamp_pairs"].as_array().filter(|p| {
            p.len() <= eo_render::light_shadow::MAX_HEADLIGHTS as usize
                && atlas["selected_vehicles"].as_u64() == Some(p.len() as u64)
        }) else {
            atlas["traffic"] = json!({"current":false,"heads":[],"rejection":"invalid_winners"});
            return;
        };
        let ordered = self.ordered;
        let rows = pairs.iter().map(|pair| {
            let tile = &pair["tile"];
            let vehicle = &pair["vehicle"];
            let resolve = || -> Result<Value, &'static str> {
                if !same_frame { return Err("frame_mismatch"); }
                if !current { return Err("publication_mismatch"); }
                if tile.as_u64().is_none()
                    || pairs.iter().filter(|p| &p["vehicle"] == vehicle || &p["tile"] == tile).count() != 1
                {
                    return Err("ambiguous_winner");
                }
                if !ordered { return Err("filtered_feed"); }
                let index = vehicle.as_u64().and_then(|k| usize::try_from(k).ok()).ok_or("draw_slot")?;
                let words: [u32; 16] = serde_json::from_value(pair["agent_words"].clone()).map_err(|_| "instance")?;
                let gpu: GpuAgent = bytemuck::cast(words);
                let feed = self.feed.ok_or("no_feed")?;
                let id = owner(self.slots, index, feed, &gpu).ok_or("no_exact_unique_vehicle")?;
                if physical(id) { return Err("physical_override"); }
                let body = held.source(id, steps)?;
                if !matches_body(body, &gpu) { return Err("simulation_pose_mismatch"); }
                let model = self.models.get(gpu.model as usize).ok_or("model")?;
                let mut tiles = atlas["tiles"].as_array().ok_or("redraw")?
                    .iter().filter(|r| &r["tile"] == tile);
                let entry = tiles.next().filter(|r| r["class"] == "headlight"
                    && &r["vehicle"] == vehicle && r["redrawn"] == true).ok_or("redraw")?;
                if tiles.next().is_some() { return Err("ambiguous_tile"); }
                let axis = serde_json::from_value(entry["axis"].clone()).map_err(|_| "axis")?;
                let heads = serde_json::from_value(pair["positions_m"].clone()).map_err(|_| "origins")?;
                if !matches_tile(&gpu, model, heads, axis) { return Err("beam_pose_mismatch"); }
                let region = (id & CORRIDOR == 0).then_some(id >> 32);
                Ok(json!({
                    "key":format!("{id:016x}"), "region":region, "sim_id":id as u32,
                    "layer":if region.is_some() { "region" } else { "corridor" },
                    "source_step":body.source_step, "source_time_s":body.source_time,
                    "kind":body.kind, "heading_rad":body.heading,
                    "model":gpu.model, "paint":gpu.color, "position_m":gpu.pos,
                    "orientation_xyzw":gpu.rot, "scale":gpu.scale, "speed_m_s":gpu.speed,
                    "axis":axis, "positions_m":heads,
                }))
            };
            let result = resolve();
            json!({"tile":tile, "vehicle":vehicle, "owner":result.as_ref().ok(), "rejection":result.as_ref().err()})
        }).collect::<Vec<_>>();
        atlas["traffic"] = json!({
            "agent_steps":steps, "sim_step":held.step, "sim_time_s":held.time,
            "corridor_step":held.corridor_step, "corridor_time_s":held.corridor_time,
            "held_publication":held.publication, "feed_publication":self.taken, "current":current, "ordered":ordered, "heads":rows,
            "scope":"Current checks the winning frame and held feed. An owner requires matching layer clock, simulation XZ, speed and heading, identical feed and GPU bytes, and both beam origins and axis. Region index and simulation ID or corridor ID in one deterministic traffic setup. Draw slots are transient. No pixel visibility or attenuation claim."
        });
    }
}

/// Instance words exist only for the CPU/GPU join. Do not serialize a
/// copy of the live agent buffer on either a linked or an unlinked shot.
pub(crate) fn finish_report(atlas: &mut Value) {
    if let Some(pairs) = atlas.get_mut("headlamp_pairs").and_then(Value::as_array_mut) {
        for pair in pairs.iter_mut().filter_map(Value::as_object_mut) {
            pair.remove("agent_words");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::output::{AgentBuffer, AgentInstance, CorridorInstance};

    #[test]
    fn headlamp_owner_matches_only_the_uploaded_lens_variant() {
        use eo_agents::{AgentMaterial, AgentVertex, GpuMesh, M_HEAD, library::Library};
        use eo_render::look::{ShaderFeatures, with_shader_features};
        let mut lib = Library::default();
        let mut model = GpuModel { class: eo_agents::CLASS_VEHICLE, ..Default::default() };
        model.wheel[0] = [1., 0.32, 1.2, 0.];
        lib.models.push(model);
        lib.meshes.push(GpuMesh { index_count: 6, ..Default::default() });
        lib.materials.push(AgentMaterial { flags: M_HEAD, ..Default::default() });
        for sign in [-1., 1.] {
            for (x, y) in [(0.6, 0.7), (0.8, 0.7), (0.7, 1.)] {
                lib.vertices.push(AgentVertex { pos: [sign * x, y, 2.5], ..Default::default() });
            }
        }
        lib.indices.extend(0..6);
        let agent = GpuAgent { scale: 1., rot: Quat::IDENTITY.to_array(), ..Default::default() };
        let wheels = [[0.78, 0.6, 2.], [-0.78, 0.6, 2.]];
        let lenses = [[0.7, 0.8, 2.5], [-0.7, 0.8, 2.5]];
        for car_lamps in [false, true] {
            with_shader_features(ShaderFeatures { car_lamps, ..ShaderFeatures::ALL }, || {
                let uploaded = uploaded_lamp_models(&lib);
                let matches = |heads| matches_tile(&agent, &uploaded[0], heads, Vec3::Z.to_array());
                assert_eq!(matches(wheels), !car_lamps);
                assert_eq!(matches(lenses), car_lamps);
            });
        }
    }

    #[test]
    fn headlamp_report_keeps_associations_without_the_instance_buffer() {
        for traffic in [None, Some(json!({"current":false})), Some(json!({"current":true}))] {
            let mut atlas = json!({"headlamp_pairs":[
                {"vehicle":52, "agent_words": [1, 2]}, {"vehicle":7, "agent_words":[3, 4]}
            ]});
            if let Some(t) = &traffic { atlas["traffic"] = t.clone(); }
            finish_report(&mut atlas);
            finish_report(&mut atlas);
            assert_eq!(atlas.get("traffic"), traffic.as_ref());
            assert_eq!(atlas["headlamp_pairs"], json!([{"vehicle":52}, {"vehicle":7}]));
        }
    }

    #[test]
    fn headlamp_slots_are_not_vehicle_ids() {
        let a = GpuAgent { pos: [5., 2., 1.], model: 2, scale: 1., rot: Quat::IDENTITY.to_array(), ..Default::default() };
        let b = GpuAgent { pos: [7., 2., 1.], ..a };
        let slot = |id, index| VehicleSlot { id, index };
        let published = [a,b];
        assert_eq!(owner(&[slot(19,0),slot(51,1)],0,&published,&a),Some(19));
        assert_eq!(owner(&[slot(19,1),slot(51,0)],1,&[b,a],&a),Some(19));
        assert_eq!(owner(&[slot(19,0)],0,&published,&b),None);
        assert_eq!(owner(&[slot(19,0),slot(51,0)],0,&published,&a),None);
        assert_eq!(owner(&[slot(19,0),slot(19,1)],0,&published,&a),None);
        assert_eq!(owner(&[slot(CORRIDOR | 19,0)],0,&published,&a),None);
        assert_eq!(owner(&[],1,&published,&b),None);
    }

    #[test]
    fn headlamp_sim_samples_keep_namespaces_and_reject_duplicates() {
        let mut fr = Frame::default();
        let mut region = AgentBuffer { origin: [10., -23.], ..Default::default() };
        let car = AgentInstance { id: 9, pos: [2.,0.,5.], heading: 0., speed: 4., ..Default::default() };
        region.vehicles.push(car);
        fr.regions.push(region.clone());
        fr.regions.push(region);
        fr.corridor.push(CorridorInstance { id: 9, pos: [5.,2.,8.], ..Default::default() });
        fr.regions[0].vehicles.push(car);
        let result = Held::from_frame(&fr, Some(7)).unwrap();
        assert!(result.unique(9).is_none());
        assert_eq!(result.unique(CORRIDOR | 9).unwrap().xz, [5.,8.]);
        let regional = result.unique((1u64<<32) | 9).unwrap();
        let a = GpuAgent { pos: [12.,2.,-18.], rot: Quat::IDENTITY.to_array(), speed: 4., ..Default::default() };
        assert!(matches_body(regional,&a));
        assert!(!matches_body(regional,&GpuAgent { speed: 4.1, ..a }));
        assert!(!matches_body(regional,&GpuAgent { rot: Quat::from_rotation_y(3.).to_array(), ..a }));
    }

    fn still(steps: usize) -> Frame {
        let step = (super::super::WARMUP_STEPS + steps) as u64;
        let time = step as f64 * FIXED_STEP_S;
        let mut region = AgentBuffer { step, time, ..Default::default() };
        region.vehicles.push(AgentInstance { id: 8, ..Default::default() });
        Frame {
            steps: step, time, regions: vec![region],
            corridor_steps: steps as u64, corridor_time: steps as f64 * FIXED_STEP_S,
            corridor: vec![CorridorInstance { id: 8, ..Default::default() }],
            ..Default::default()
        }
    }

    #[test]
    fn headlamp_stationary_car_requires_held_feed_and_current_region_stamp() {
        let mut frame = still(120);
        let hold = |f: &Frame| Held::from_frame(f, Some(7)).unwrap();
        let held = hold(&frame);
        assert!(held.same_publication(Some(7), 120));
        assert!(held.source(8, 120).is_ok());
        assert!(!held.same_publication(Some(8), 120));
        assert!(!held.same_publication(None, 120));
        assert!(!held.same_publication(Some(7), 119));
        assert!(!Held::from_frame(&frame, None).unwrap().same_publication(None, 120));
        frame.regions[0].step -= 1;
        assert!(matches!(hold(&frame).source(8, 120), Err("body_publication_mismatch")));
        frame.regions[0].step += 1;
        frame.regions[0].time -= FIXED_STEP_S;
        assert!(matches!(hold(&frame).source(8, 120), Err("body_publication_mismatch")));
        frame.time -= FIXED_STEP_S;
        assert!(!hold(&frame).same_publication(Some(7), 120));
    }

    #[test]
    fn headlamp_corridor_requires_its_own_post_warmup_clock() {
        let key = CORRIDOR | 8;
        let mut frame = still(120);
        let hold = |f: &Frame| Held::from_frame(f, Some(7)).unwrap();
        let held = hold(&frame);
        assert_ne!(held.step, held.corridor_step);
        assert_eq!(held.source(key, 120).unwrap().source_step, 120);
        frame.corridor_time -= FIXED_STEP_S;
        assert!(matches!(hold(&frame).source(key, 120), Err("corridor_clock")));
        frame.corridor_steps -= 1;
        assert!(matches!(hold(&frame).source(key, 120), Err("corridor_clock")));
        frame.corridor_time = frame.time;
        frame.corridor_steps = frame.steps;
        assert!(matches!(hold(&frame).source(key, 120), Err("corridor_clock")));
        frame.corridor_time = f64::NAN;
        frame.corridor_steps = 120;
        assert!(matches!(hold(&frame).source(key, 120), Err("corridor_clock")));
        frame.corridor.clear();
        frame.corridor_steps = 0;
        frame.corridor_time = 0.;
        let without = hold(&frame);
        assert!(without.source(8, 120).is_ok());
        assert!(matches!(without.source(key, 120), Err("no_unique_sim_vehicle")));
    }

    #[test]
    fn headlamp_current_winner_rejects_reused_feed_numbers_and_stale_rows() {
        let mut frame = still(120);
        let held = Held::from_frame(&frame, Some(7)).unwrap();
        let car = GpuAgent { scale: 1., rot: Quat::IDENTITY.to_array(), color: 0xff123456, ..Default::default() };
        let models = [GpuModel { class: eo_agents::CLASS_VEHICLE, radius: 2., ..Default::default() }];
        let slots = [VehicleSlot { id: 8, index: 0 }];
        let feed = Arc::new(vec![car]);
        let before = Arc::downgrade(&feed);
        let after = Published {
            feed: Some(&feed), sequence: Some(7), taken: 7, step: frame.steps, time: frame.time,
            corridor_step: frame.corridor_steps, ordered: true, slots: &slots, models: &models,
        };
        let words: [u32; 16] = bytemuck::cast(car);
        // Replay the winning atlas receipt contract including a vehicle
        // whose low beams did not reach any cluster.
        let atlas = json!({
            "status":"measured","frame":96,"selected_vehicles":1,
            "headlamp_pairs":[{"tile":16,"vehicle":0,"agent_words":words,"clustered_assignments":0,
                "positions_m":[[0.62,0.7,1.7],[-0.62,0.7,1.7]]}],
            "tiles":[{"tile":16,"class":"headlight","vehicle":0,"redrawn":true,"axis":[0.,0.,1.]}]
        });
        let join = |state: Published<'_>, saved: &Value, snap: &Held, physical: bool| {
            let mut copy = saved.clone();
            state.attach(&mut copy, Some(96), 120, snap, &before, |_| physical);
            copy["traffic"].take()
        };
        let ok = join(after, &atlas, &held, false);
        assert_eq!(ok["current"], true);
        assert_eq!(ok["heads"][0]["owner"]["key"], "0000000000000008");
        assert!(ok["heads"][0]["rejection"].is_null());
        let replacement = Arc::new(vec![car]);
        for state in [
            Published { feed: Some(&replacement), ..after },
            Published { feed: None, ..after },
            Published { taken: 8, ..after },
            Published { sequence: None, ..after },
            Published { step: frame.steps - 1, ..after },
            Published { corridor_step: 119, ..after },
            Published { time: frame.time - FIXED_STEP_S, ..after },
        ] {
            let result = join(state, &atlas, &held, false);
            assert_eq!(result["current"], false);
            assert!(result["heads"][0]["owner"].is_null());
            assert_eq!(result["heads"][0]["rejection"], "publication_mismatch");
        }
        let rejects = |result: Value, why: &str| {
            assert!(result["heads"][0]["owner"].is_null());
            assert_eq!(result["heads"][0]["rejection"], why);
        };
        let mut bad = atlas.clone();
        bad["frame"] = json!(95);
        rejects(join(after, &bad, &held, false), "frame_mismatch");
        let mut bad = atlas.clone();
        bad["headlamp_pairs"][0]["agent_words"][8] = json!(0);
        rejects(join(after, &bad, &held, false), "no_exact_unique_vehicle");
        let mut bad = atlas.clone();
        bad["tiles"][0]["redrawn"] = json!(false);
        rejects(join(after, &bad, &held, false), "redraw");
        let mut bad = atlas.clone();
        bad["tiles"].as_array_mut().unwrap().push(atlas["tiles"][0].clone());
        rejects(join(after, &bad, &held, false), "ambiguous_tile");
        rejects(join(after, &atlas, &held, true), "physical_override");
        rejects(join(Published { ordered: false, ..after }, &atlas, &held, false), "filtered_feed");
        frame.regions[0].step -= 1;
        let stale = Held::from_frame(&frame, Some(7)).unwrap();
        let result = join(after, &atlas, &stale, false);
        assert_eq!(result["current"], true);
        rejects(result, "body_publication_mismatch");
    }

    #[test]
    fn headlamp_snapshot_refuses_oversize_input_before_allocating_its_table() {
        let mut frame = still(120);
        frame.regions[0].vehicles.resize(eo_render::agents::AGENT_CAPACITY as usize, AgentInstance::default());
        assert!(Held::from_frame(&frame, Some(7)).is_none());
    }

    #[test]
    fn headlamp_join_checks_both_origins_and_the_atlas_axis() {
        let car = GpuAgent { scale: 1., rot: Quat::IDENTITY.to_array(), ..Default::default() };
        let model = GpuModel { class: eo_agents::CLASS_VEHICLE, radius: 2., ..Default::default() };
        let mut heads = [[0.62,0.7,1.7],[-0.62,0.7,1.7]];
        assert!(matches_tile(&car,&model,heads,Vec3::Z.to_array()));
        assert!(!matches_tile(&car,&model,heads,Vec3::X.to_array()));
        heads[1][2] += 0.1;
        assert!(!matches_tile(&car,&model,heads,Vec3::Z.to_array()));
    }
}
