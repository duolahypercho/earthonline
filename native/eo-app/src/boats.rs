//! The moored boats' poses each frame (`--no-boat-motion` leaves them at
//! rest): the physics' for the boats a body carries (eo-player `harbour`,
//! near the player), else floating at rest on the drawn sea within
//! `FLOAT_RADIUS_M` of the camera (`harbour::float_pose_with`), else at rest.
//! Both read the sea the water draws (eo-water `sea`, the water's plan and
//! clock), so where its waves run the boats ride them and where it lies
//! still they do. Written to the props' boat block (heave in the height,
//! yaw, roll and pitch in the instance word, eo-props `boats::afloat_word`).

use eo_player::harbour::{self, Fleet, Moored, Sea};
use eo_render::props::GpuPropInstance;
use eo_render::rt_scene::{DYN_PROP_YAW_RAD, RtPropInstance};
use eo_render::{GpuContext, Renderer};
use glam::{DQuat, DVec3, EulerRot, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

/// The fleet shares one GPU allocation outside the tile lists. Keep the
/// meshes the loader actually registered, including its close-view fallback.
#[derive(Clone, Debug, Default)]
pub(crate) struct FleetModels {
    hulls: [bool; eo_props::boats::BODIES.len()],
    close: [bool; eo_props::boats::BODIES.len()],
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(crate) struct Inventory {
    pub ready: bool,
    pub slots: usize,
    pub hulls: usize,
    pub close: usize,
    pub afloat: usize,
}

impl FleetModels {
    pub fn read(models: &[eo_render::props_lib::GpuPropModel]) -> Self {
        use eo_render::props_lib::NONE;
        let mut result = Self::default();
        for i in 0..result.hulls.len() {
            if let Some(model) = models.get(eo_render::props_lib2::BOAT_BASE as usize + i) {
                result.hulls[i] = model.meshes[0] != NONE;
                result.close[i] = model.meshes[3] != NONE && model.lod[2] > 0.0;
            }
        }
        result
    }

    /// Inspect the submitted instance block only on an inventory request.
    /// A posed boat and a hull with a usable cabin are separate facts.
    pub fn inventory(&self, ready: bool, ids: impl Iterator<Item = u32>, poses: &[GpuPropInstance]) -> Inventory {
        let mut result = Inventory { ready, ..Default::default() };
        for (slot, id) in ids.enumerate() {
            result.slots += 1;
            if !ready { continue; }
            let Some(i) = id.checked_sub(eo_render::props_lib2::BOAT_BASE) else { continue };
            let i = i as usize;
            if self.hulls.get(i) != Some(&true) { continue; }
            result.hulls += 1;
            result.close += usize::from(self.close[i]);
            if let Some(pose) = poses.get(slot) {
                result.afloat += usize::from(pose.model == id && pose.pad & eo_props::boats::AFLOAT_BIT != 0);
            }
        }
        result
    }
}

/// Boats past this from the camera lie at rest (a 10 m hull is a few pixels there).
pub const FLOAT_RADIUS_M: f64 = 2500.0;
/// Boats within this of the camera float on the sea's exact height over each point
/// (eo-water `sea::inverse`); past it to first order, a few centimetres off in a storm
/// (eo-water `tests/sea.rs`: 122 mm rms on the storm's open Pacific, a fifth of a pixel
/// at 500 m), for a fifth of the reads.
pub const EXACT_RADIUS_M: f64 = 500.0;
/// (dry hulls, `--no-dry-hulls`) The hulls within this of the camera keep the sea
/// out (the nearest `eo_render::water::HULLS`): past it a cockpit is a few pixels.
pub const HULL_RADIUS_M: f64 = 200.0;

/// Each body's hull form (eo-props `boats::hull_form`) from its full level's
/// mesh (the GLB its provenance pins, digest-checked), in `BODIES` order; None
/// for a body whose file is missing or refused.
pub fn hull_forms(repo: &std::path::Path) -> Vec<Option<eo_props::boats::HullForm>> {
    let bodies = match eo_props::boats::load_bodies(repo) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("boats: no hull forms ({e:#}); the sea is drawn inside the hulls");
            return vec![];
        }
    };
    bodies
        .iter()
        .map(|b| {
            let l = &b.lods[0];
            let asset = eo_assets::manifest::AssetRef { url: format!("/{}", l.path.trim_start_matches("public/")), sha256: l.sha256.clone(), bytes: l.bytes, storey: None };
            let form = eo_assets::glb::read_verified(&repo.join(&l.path), &asset).and_then(|bytes| eo_assets::glb::cook_glb_extensions_only(&bytes)).map(|m| eo_props::boats::hull_form(&m.positions, b));
            match form {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("boats: {}: no hull form ({e:#})", b.name);
                    None
                }
            }
        })
        .collect()
}

/// (dry hulls) A hull as the sea's fragments test it, at its pose.
fn gpu_hull(f: &eo_props::boats::HullForm, p: DVec3, q: DQuat) -> eo_render::water::GpuHull {
    let reach = f.z0.abs().max(f.z1.abs()) + f.half_beam.iter().fold(0.0f64, |m, b| m.max(*b)) + f.deck.max(f.draft) + 0.5;
    let hb = |k: usize| f.half_beam.get(k).copied().unwrap_or(0.0) as f32;
    eo_render::water::GpuHull {
        pos: [p.x as f32, p.y as f32, p.z as f32, f.deck as f32],
        rot: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
        ends: [f.z0 as f32, f.z1 as f32, f.draft as f32, reach as f32],
        beam: [[hb(0), hb(1), hb(2), hb(3)], [hb(4), hb(5), hb(6), hb(7)], [hb(8), 0.0, 0.0, 0.0]],
    }
}

pub struct BoatMotion {
    fleet: Arc<Fleet>,
    /// per fleet boat, its render model (`props_lib2::BOAT_BASE` + body).
    models: Vec<u32>,
    water: Arc<eo_water::WaterData>,
    sea: Option<Arc<Sea>>,
    state: Option<eo_water::waves::SeaState>,
    building: Option<(eo_water::waves::SeaState, std::thread::JoinHandle<eo_water::sea::SeaField>)>,
    physics: HashMap<usize, (DVec3, DQuat)>,
    unmoored: Vec<usize>,
    instances: Vec<GpuPropInstance>,
    samples: Vec<harbour::MooringSamples>,
    hulls_in_water: bool,
    /// (dry hulls) per body its hull form, once read (`hull_forms`, on a thread of its own)
    forms: Option<Vec<Option<eo_props::boats::HullForm>>>,
    forms_job: Option<std::thread::JoinHandle<Vec<Option<eo_props::boats::HullForm>>>>,
    /// (diagnostic) `EO_BOAT_TRACE=<file>`: see [`Trace`].
    trace: Option<Trace>,
}

/// (diagnostic) `EO_BOAT_TRACE=<file.csv>`: once the sea is built, a line per
/// fleet boat with its place (the shore's distance and hold, the place's
/// cascade amplitudes, the drawn sea's significant height there); then every
/// frame a line per boat within `TRACE_RADIUS_M` of the eye with its pose
/// (heave over the still sea, roll and pitch). How the boats' motion is measured.
struct Trace {
    out: std::io::BufWriter<std::fs::File>,
    /// the sea state whose places were written last
    places: Option<eo_water::waves::SeaState>,
}

const TRACE_RADIUS_M: f64 = 150.0;

impl Trace {
    fn open() -> Option<Self> {
        let path = std::env::var_os("EO_BOAT_TRACE")?;
        let f = std::fs::File::create(&path).map_err(|e| eprintln!("boats: trace {}: {e}", std::path::Path::new(&path).display())).ok()?;
        Some(Self { out: std::io::BufWriter::new(f), places: None })
    }

    fn places(&mut self, fleet: &Fleet, water: &eo_water::WaterData, plan: &eo_water::waves::Plan) {
        use std::io::Write;
        self.places = Some(plan.state);
        let places = eo_water::sea::Places::drawn(plan);
        let (bay, pac) = (plan.state.bay, plan.state.pacific);
        let _ = writeln!(self.out, "plan,storm {:.3},chop {:.3},bay u10 {:.2} hs {:.3} tp {:.2},pacific u10 {:.2},e_gpu {:?}", plan.state.storm, plan.chop, bay.u10, bay.hs(), bay.tp(), pac.u10, plan.e_gpu);
        // (gain: the shore's on the swell and the long sea; gain_chop: on the chop under 7 m, the basin chop's)
        let _ = writeln!(self.out, "place,boat,x,z,loa,beam,mass_kg,shore_m,beach,gain,amp0,amp1,amp2,amp3,hs_hull_m,hs_all_m,storm,chop,heading_rad,gain_chop");
        for (i, m) in fleet.boats.iter().enumerate() {
            let shore = eo_water::sea::Shore::of(&water.field, m.pos[0], m.pos[1]);
            let gain = places.shore_gains(shore);
            let amp = places.amp(m.pos[0], m.pos[1]);
            let var = |n: usize| (0..n).map(|c| (amp[c] * gain[c]).powi(2) * plan.e_gpu[c]).sum::<f64>();
            let _ = writeln!(
                self.out,
                "place,{i},{:.2},{:.2},{:.2},{:.2},{:.0},{:.2},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3},{:.3},{:.4},{:.4}",
                m.pos[0], m.pos[1], m.hull.loa, m.hull.beam, m.hull.mass_kg, shore.signed_m, shore.beach, gain[0], amp[0], amp[1], amp[2], amp[3],
                4.0 * var(eo_water::sea::HULL_CASCADES).sqrt(), 4.0 * var(eo_water::waves::CASCADES).sqrt(), plan.state.storm, plan.chop, m.heading, gain[eo_water::sea::BASIN_CASCADE]
            );
        }
        let _ = writeln!(self.out, "pose,t,boat,heave_m,roll_rad,pitch_rad,sea_h_m,source");
    }

    #[allow(clippy::too_many_arguments)]
    fn pose(&mut self, t: f64, i: usize, heave: f64, q: DQuat, yaw: f64, sea_h: Option<f64>, source: &str) {
        use std::io::Write;
        // the hull's own roll and pitch (the instance's: q = Ry(yaw) Rx(pitch) Rz(roll))
        let (_, pitch, roll) = (DQuat::from_rotation_y(-yaw) * q).to_euler(EulerRot::YXZ);
        let _ = writeln!(self.out, "pose,{t:.4},{i},{heave:.5},{roll:.6},{pitch:.6},{:.5},{source}", sea_h.unwrap_or(f64::NAN));
    }
}

impl BoatMotion {
    pub(crate) fn poses(&self) -> &[GpuPropInstance] {
        &self.instances
    }

    /// `repo`: where the bodies' files are, for their hull forms (`dry_hulls`: `--no-dry-hulls` reads none).
    pub fn new(fleet: Arc<Fleet>, models: Vec<u32>, water: Arc<eo_water::WaterData>, repo: std::path::PathBuf, dry_hulls: bool) -> Self {
        let instances = rest_instances(&fleet, &models);
        let samples = fleet.boats.iter().map(|_| harbour::MooringSamples::default()).collect();
        let forms_job = dry_hulls.then(|| std::thread::Builder::new().name("eo-boats-hulls".into()).spawn(move || hull_forms(&repo)).expect("spawn hull forms"));
        Self { fleet, models, water, sea: None, state: None, building: None, physics: HashMap::new(), unmoored: vec![], instances, samples, hulls_in_water: false, forms: None, forms_job, trace: Trace::open() }
    }

    /// The sea the boats float on, once built for the water's sea state.
    pub fn sea(&self) -> Option<Arc<Sea>> {
        self.sea.clone()
    }

    /// The poses the physics' bodies have this frame (fleet index, waterline middle, rotation).
    pub fn set_physics(&mut self, poses: Vec<(usize, DVec3, DQuat)>, is_unmoored: impl Fn(usize) -> bool) {
        self.physics.clear();
        self.unmoored.clear();
        for (index, pos, rot) in poses {
            self.physics.insert(index, (pos, rot));
            if is_unmoored(index) {
                self.unmoored.push(index);
            }
        }
    }

    /// Include the current positions of hulls outside their original berths in the prop cull.
    pub fn bounds(&self, mut moorings: eo_render::props::PropRegion) -> eo_render::props::PropRegion {
        for index in &self.unmoored {
            let p = self.physics[index].0.as_vec3().to_array();
            moorings = moorings.union(eo_render::props::PropRegion { min: p, max: p, max_scale: 1.0 });
        }
        moorings
    }

    /// Move the traced instance of each released boat with its existing fleet index.
    /// Batch this with the usual spatial refresh and trigger it for material boat
    /// motion even when the camera is still, as viewed from a dock.
    pub fn update_ray_poses(&self, boats: &mut [RtPropInstance], refresh: bool) -> bool {
        const MOVE_M: f32 = 1.0;
        let mut moved = false;
        for &index in &self.unmoored {
            let Some(boat) = boats.get_mut(index) else { continue };
            let (pos, rot) = self.physics[&index];
            let pos = pos.as_vec3();
            let yaw = rot.to_euler(EulerRot::YXZ).0 as f32;
            let turn = (yaw - boat.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            if refresh || pos.distance_squared(Vec3::from(boat.pos)) > MOVE_M * MOVE_M
                || turn.abs() > DYN_PROP_YAW_RAD
            {
                boat.pos = pos.to_array();
                boat.yaw = yaw;
                moved = true;
            }
        }
        moved
    }

    /// Keep the sea on the water's plan: a new sea state builds its field on a thread.
    fn pump_sea(&mut self, renderer: &Renderer) {
        let Some(plan) = renderer.water.get().and_then(|w| w.plan()) else { return };
        if self.state == Some(plan.state) {
            return;
        }
        if let Some((st, job)) = self.building.take() {
            if st == plan.state && job.is_finished() {
                if let Ok(field) = job.join() {
                    self.sea = Some(Sea::new(Arc::new(field), self.water.clone() as Arc<dyn harbour::ShoreLookup>));
                    self.state = Some(st);
                }
                return;
            }
            if st == plan.state {
                self.building = Some((st, job));
                return;
            }
        }
        let st = plan.state;
        self.building = Some((st, std::thread::Builder::new().name("eo-boats-sea".into()).spawn(move || eo_water::sea::SeaField::new(&plan)).expect("spawn sea field")));
    }

    /// Pose every boat now and write the props' boat block (`block`: at, n).
    pub fn update(&mut self, ctx: &GpuContext, renderer: &Renderer, block: (u32, u32), eye: Vec3) {
        self.pump_sea(renderer);
        let Some(sea) = self.sea.clone() else { return };
        if block.1 as usize != self.instances.len() {
            return;
        }
        let t = renderer.water_clock();
        let sea_y = self.fleet.sea_y + eo_water::tide::offset_m();
        if let Some(tr) = self.trace.as_mut() {
            if let Some(plan) = renderer.water.get().and_then(|w| w.plan()).filter(|p| tr.places != Some(p.state)) {
                tr.places(&self.fleet, &self.water, &plan);
            }
        }
        let (mut float_s, mut floated) = (0.0, 0usize);
        // An inland camera needs no wave grids. All floating boats share one lookup.
        let now = std::cell::LazyCell::new(|| sea.try_at(t));
        let mut changed = self.instances.len()..0;
        for (i, m) in self.fleet.boats.iter().enumerate() {
            let physical = self.physics.get(&i);
            let [x, z] = physical.map_or(m.pos, |(p, _)| [p.x, p.z]);
            let distance_sq = (x - eye.x as f64).powi(2) + (z - eye.z as f64).powi(2);
            let (pose, source) = match physical {
                Some(p) => (Some(*p), "body"),
                None if distance_sq <= FLOAT_RADIUS_M.powi(2) => {
                    let t0 = self.trace.as_ref().map(|_| std::time::Instant::now());
                    let how = if distance_sq <= EXACT_RADIUS_M.powi(2) { eo_water::sea::inverse() } else { eo_water::sea::Inverse::FirstOrder };
                    let pose = now.as_ref().map(|s| self.samples[i].pose(s, m, sea_y, how));
                    if let Some(t0) = t0 {
                        float_s += t0.elapsed().as_secs_f64();
                    }
                    floated += 1;
                    (pose, "float")
                }
                None => (None, "rest"),
            };
            let next = if let Some((p, q)) = pose {
                if let Some(tr) = self.trace.as_mut().filter(|_| distance_sq <= TRACE_RADIUS_M.powi(2)) {
                    let yaw = q.to_euler(EulerRot::YXZ).0;
                    tr.pose(t, i, p.y - sea_y, q, yaw, now.as_ref().map(|s| s.sample(p.x, p.z).height), source);
                }
                instance(p, q, self.models[i])
            } else if distance_sq > FLOAT_RADIUS_M.powi(2) {
                rest_instance(m, sea_y, self.models[i])
            } else {
                if let Some(tr) = self.trace.as_mut().filter(|_| distance_sq <= TRACE_RADIUS_M.powi(2)) {
                    tr.pose(t, i, f64::NAN, DQuat::IDENTITY, 0.0, None, "unbuilt");
                }
                continue;
            };
            if self.instances[i] != next {
                self.instances[i] = next;
                changed.start = changed.start.min(i);
                changed.end = i + 1;
            }
        }
        self.send_hulls(ctx, renderer, eye);
        if eo_render::room_base::asked() || eo_render::true_sources::on() {
            eo_render::room_base::set_moving("boats", self.cabins(eye));
            eo_render::room_base::set_moving_lamps("boats", self.cabin_lamps(eye, renderer.look.time_of_day()));
        }
        if let Some(tr) = self.trace.as_mut() {
            use std::io::Write;
            let _ = writeln!(tr.out, "frame,{t:.4},{:.4},{floated}", float_s * 1e3);
            let _ = tr.out.flush();
        }
        // The props cull reads each instance's current position. The city's lists
        // have their own bounds (eo-render `write_prop_poses`).
        if !changed.is_empty() {
            let offset = (block.0 as u64 + changed.start as u64) * std::mem::size_of::<GpuPropInstance>() as u64;
            renderer.write_prop_poses(&ctx.queue, offset, bytemuck::cast_slice(&self.instances[changed]));
        }
    }
}

impl BoatMotion {
    /// (`--interior-light`) The cabins of the boats within `CABINS_M`, their poses held to 5 cm and
    /// half a degree so a boat at its berth does not rewrite the table every frame.
    fn cabins(&self, eye: Vec3) -> Vec<eo_render::interior_volumes::InteriorVolume> {
        const CABINS_M: f32 = 40.0;
        let step = |v: f32, by: f64| (f64::from(v) / by).round() * by;
        self.instances
            .iter()
            .enumerate()
            .filter(|(_, i)| Vec3::from(i.pos).distance(eye) < CABINS_M)
            .filter_map(|(k, i)| {
                let body = eo_props::boats::BODIES.get((self.models[k] - eo_render::props_lib2::BOAT_BASE) as usize)?;
                let at = [step(i.pos[0], 0.05), step(i.pos[1], 0.05), step(i.pos[2], 0.05)];
                eo_render::room_base::boat_room(body, at, step(i.yaw, 0.5f64.to_radians()))
            })
            .collect()
    }

    /// (`--interior-light`) The lamps of those cabins, at the same poses.
    fn cabin_lamps(&self, eye: Vec3, hour: f64) -> Vec<eo_render::shop_lights::GpuShopLight> {
        let step = |v: f32, by: f64| (f64::from(v) / by).round() * by;
        self.instances
            .iter()
            .enumerate()
            .filter(|(_, i)| Vec3::from(i.pos).distance(eye) < 40.0)
            .filter_map(|(k, i)| {
                let body = eo_props::boats::BODIES.get((self.models[k] - eo_render::props_lib2::BOAT_BASE) as usize)?;
                let at = [step(i.pos[0], 0.05), step(i.pos[1], 0.05), step(i.pos[2], 0.05)];
                Some(eo_render::room_base::boat_lamps(body, at, step(i.yaw, 0.5f64.to_radians()), hour))
            })
            .flatten()
            .collect()
    }

    /// (dry hulls) The hulls nearest the camera, at their poses this frame, to the sea.
    fn send_hulls(&mut self, ctx: &GpuContext, renderer: &Renderer, eye: Vec3) {
        let Some(water) = renderer.water.get() else { return };
        if self.forms.is_none() && self.forms_job.as_ref().is_some_and(|j| j.is_finished()) {
            self.forms = self.forms_job.take().and_then(|j| j.join().ok());
        }
        let Some(forms) = self.forms.as_ref() else { return };
        let eye = DVec3::new(eye.x as f64, eye.y as f64, eye.z as f64);
        let mut near: Vec<(f64, eo_render::water::GpuHull)> = vec![];
        for (i, inst) in self.instances.iter().enumerate() {
            let body = (self.models[i] - eo_render::props_lib2::BOAT_BASE) as usize;
            let Some(Some(f)) = forms.get(body) else { continue };
            let p = DVec3::new(inst.pos[0] as f64, inst.pos[1] as f64, inst.pos[2] as f64);
            let distance_sq = p.distance_squared(eye);
            if distance_sq > HULL_RADIUS_M.powi(2) {
                continue;
            }
            // the pose the props draw: yaw, then the afloat word's pitch and roll (`instance`)
            let (roll, pitch) = if inst.pad & eo_props::boats::AFLOAT_BIT != 0 {
                let r = (inst.pad & 0xffff) as u16 as i16 as f64;
                let pt = ((inst.pad >> 16) & 0x7fff) as i32;
                let pt = if pt >= 16384 { pt - 32768 } else { pt } as f64;
                (r * eo_props::boats::AFLOAT_STEP_RAD, pt * eo_props::boats::AFLOAT_STEP_RAD)
            } else {
                (0.0, 0.0)
            };
            let q = DQuat::from_rotation_y(inst.yaw as f64) * DQuat::from_rotation_x(pitch) * DQuat::from_rotation_z(roll);
            near.push((distance_sq, gpu_hull(f, p, q)));
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let hulls: Vec<_> = near.into_iter().take(eo_render::water::HULLS).map(|h| h.1).collect();
        if !hulls.is_empty() || self.hulls_in_water {
            water.set_hulls(&ctx.queue, &hulls);
        }
        self.hulls_in_water = !hulls.is_empty();
    }
}

fn instance(p: DVec3, q: DQuat, model: u32) -> GpuPropInstance {
    // q = Ry(yaw) Rx(pitch) Rz(roll): the shader turns roll, then pitch, then yaw (props_types.wgsl `pr_local`).
    let (yaw, pitch, roll) = q.to_euler(EulerRot::YXZ);
    GpuPropInstance { pos: [p.x as f32, p.y as f32, p.z as f32], yaw: yaw as f32, scale: [1.0; 3], model, variant: 0, lamp: 0, slope: 0.0, pad: eo_props::boats::afloat_word(roll, pitch) }
}

/// The fleet at rest on the still water, in its order (the props' first upload).
pub fn rest_instances(fleet: &Fleet, models: &[u32]) -> Vec<GpuPropInstance> {
    fleet.boats.iter().zip(models).map(|(m, &model)| rest_instance(m, fleet.sea_y, model)).collect()
}

fn rest_instance(m: &Moored, sea_y: f64, model: u32) -> GpuPropInstance {
    GpuPropInstance { pos: [m.pos[0] as f32, sea_y as f32, m.pos[1] as f32], yaw: m.yaw() as f32, scale: [1.0; 3], model, variant: 0, lamp: 0, slope: 0.0, pad: 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_counts_only_uploaded_hulls_and_matching_poses() {
        use eo_render::props_lib::{GpuPropModel, NONE};
        use eo_render::props_lib2::BOAT_BASE as first;
        let mut rows = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; first as usize + 3];
        rows[first as usize].meshes = [0, 1, 2, 3];
        rows[first as usize].lod[2] = 35.0;
        rows[first as usize + 1].meshes = [4, 5, 6, NONE];
        let library = FleetModels::read(&rows);
        let ids = [first, first + 1, first + 2, first + 1, first + 1];
        let mut moved = ids.map(|id| instance(DVec3::ZERO, DQuat::IDENTITY, id));
        moved[3].pad = 0;
        moved[4].model = first;
        let queued = library.inventory(false, ids.into_iter(), &moved);
        assert_eq!((queued.slots, queued.hulls, queued.close, queued.afloat), (5, 0, 0, 0));
        let resident = library.inventory(true, ids.into_iter(), &moved);
        assert_eq!((resident.slots, resident.hulls, resident.close, resident.afloat), (5, 4, 1, 2));
        assert_eq!(library.inventory(true, ids.into_iter(), &[]).afloat, 0);
    }

    fn repo() -> std::path::PathBuf {
        let mut root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        while !root.join("public/assets/boats").exists() {
            assert!(root.pop(), "repo root not found");
        }
        root
    }

    /// The sea's test of a hull (water.wgsl `w_in_hull`), in f64.
    fn in_hull(h: &eo_render::water::GpuHull, p: DVec3) -> bool {
        let d = p - DVec3::new(h.pos[0] as f64, h.pos[1] as f64, h.pos[2] as f64);
        if d.x * d.x + d.z * d.z > (h.ends[3] as f64).powi(2) {
            return false;
        }
        let q = DVec3::new(-h.rot[0] as f64, -h.rot[1] as f64, -h.rot[2] as f64);
        let w = h.rot[3] as f64;
        let t = 2.0 * q.cross(d);
        let l = d + w * t + q.cross(t);
        let beam: Vec<f64> = h.beam.iter().flatten().map(|b| *b as f64).collect();
        let s = (l.z - h.ends[0] as f64) / (h.ends[1] - h.ends[0]) as f64 * 8.0;
        let hb = if (0.0..=8.0).contains(&s) {
            let i = (s.floor() as usize).min(7);
            beam[i] + (beam[i + 1] - beam[i]) * (s - i as f64)
        } else {
            0.0
        };
        l.y < h.pos[3] as f64 && l.y > -h.ends[2] as f64 && l.x.abs() < hb
    }

    #[test]
    fn every_body_has_a_hull_form_inside_its_hull() {
        let forms = hull_forms(&repo());
        let bodies = eo_props::boats::load_bodies(&repo()).unwrap();
        assert_eq!(forms.len(), eo_props::boats::BODIES.len());
        for (b, f) in bodies.iter().zip(&forms) {
            let f = f.as_ref().unwrap_or_else(|| panic!("{}: no hull form", b.name));
            let widest = f.half_beam.iter().fold(0.0f64, |m, v| m.max(*v));
            println!("{:14} waterline {:.2} to {:.2} m, widest half-beam {:.2} m (hull beam {:.2}), deck line {:.2} m, draft {:.2}: {:.2?}", b.name, f.z0, f.z1, widest, b.beam, f.deck, f.draft, f.half_beam);
            // the waterline spans most of the length, within the beam, the deck over the water
            assert!(f.z1 - f.z0 > 0.8 * b.loa && f.z1 - f.z0 <= b.loa, "{}: waterline {} m of {}", b.name, f.z1 - f.z0, b.loa);
            assert!(widest > 0.3 * b.beam && widest < 0.5 * b.beam, "{}: half-beam {widest} of a {} m beam", b.name, b.beam);
            assert!(f.deck > 0.15 && f.deck < 2.0, "{}: deck line {}", b.name, f.deck);
        }
    }

    #[test]
    fn the_seas_test_follows_the_boats_pose() {
        let forms = hull_forms(&repo());
        let f = forms[4].expect("fishingBoat-a");
        let p = DVec3::new(-170.0, -0.55 + 0.2, -4400.0);
        // yawed, pitched and rolled as a boat on a wave (instance(): yaw, pitch, roll)
        let (yaw, pitch, roll) = (0.7, 0.05, -0.12);
        let q = DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(pitch) * DQuat::from_rotation_z(roll);
        let h = gpu_hull(&f, p, q);
        let mut inside = 0;
        for i in 0..40 {
            for j in 0..20 {
                for y in [-0.3, 0.2, 0.6] {
                    let local = DVec3::new(-2.5 + 5.0 * j as f64 / 19.0, y, -7.0 + 14.0 * i as f64 / 39.0);
                    let world = p + q * local;
                    let want = f.contains([local.x, local.y, local.z]);
                    assert_eq!(in_hull(&h, world), want, "at local {local:?}");
                    inside += usize::from(want);
                }
            }
        }
        assert!(inside > 300, "{inside} points inside");
    }
}
