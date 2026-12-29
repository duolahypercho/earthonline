//! Transfer markers are supplied alongside one simulation snapshot. Match the
//! rider and parked bike by their persistent IDs, never by nearest position.
//! Replace an admitted live slot in place. Ordinary walking, traffic and
//! riding still use the existing feed when the prerequisites are absent.
use super::*;
use crate::{HERO_MAX_JOINTS, bicycle::RiderFit, occupants::Posture, pose_pool::LIVE_POSE_JOINTS};
use eo_sim::output::{AgentBuffer, FLAG_PARKED, KIND_BICYCLE};

/// Region-qualified simulation identities paired with draw indices. The
/// rider keeps the same walker key while seated, even without a walker slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CyclePair {
    pub bike_id: u64,
    pub rider_id: u64,
    pub bike_index: usize,
    pub rider_index: usize,
}

fn key(region: usize, id: u32) -> u64 {
    ((region as u64) << 32) | u64::from(id)
}

pub(super) fn reports(frame: &Frame, enabled: bool, explicit: Option<(usize, CycleReport)>)
    -> Vec<(usize, CycleReport)>
{
    if !enabled && explicit.is_none() { return Vec::new(); }
    frame.regions.iter().enumerate().filter_map(|(index, region)| {
        let (step, time, report) = region.cycle?;
        if step != region.step || !time.is_finite() || time != region.time || time != frame.time
            || explicit.is_some_and(|expected| expected != (index, report))
        {
            return None;
        }
        Some((index, report))
    }).collect()
}

/// Riding suppresses the ordinary walker. A rider exists only when both
/// vehicle channels agree on the same seated owner and the same motion.
fn seated_owner(region: &AgentBuffer, report: CycleReport) -> Option<u16> {
    if !report.active || !report.riding || report.parked || report.phase != "ride"
        || report.transfer.is_some() || report.owner == ID_NONE || report.bike == ID_NONE
        || !report.speed.is_finite() || report.speed < 0. || !report.metres.is_finite() || report.metres < 0.
        || !report.yaw.is_finite() || !report.position.iter().chain(region.origin.iter()).all(|x| x.is_finite())
    {
        return None;
    }
    let body = unique(region.vehicles.iter().filter(|v| v.id == report.bike))?;
    let owner = unique(region.vehicle_rich.iter().filter(|v| v.vehicle_id == report.bike))?;
    let walker = eo_sim::life::RESIDENT_WALKER_ID_BASE.checked_add(report.owner)?;
    let [x,y,z] = report.position;
    let expected = [(x-region.origin[0]) as f32, y as f32, (z-region.origin[1]) as f32];
    if body.kind != KIND_BICYCLE || body.flags & FLAG_PARKED != 0 || body.vehicle_surface_y().is_none()
        || body.pos != expected || body.speed != report.speed as f32
        || body.heading != report.yaw as f32 || body.anim != report.metres as f32
        || owner.parked || owner.owner_citizen_id != report.owner || owner.seated_driver_citizen_id != report.owner
        || region.walkers.iter().any(|w| w.id == walker)
        || region.npc_rich.iter().any(|p| p.citizen_id == report.owner || p.walker_id == walker)
        || region.vehicle_rich.iter().any(|v| v.vehicle_id != report.bike && v.seated_driver_citizen_id == report.owner)
    {
        return None;
    }
    Some(owner.driver_avatar_override)
}

struct TransferSample {
    walker: u32,
    avatar: u16,
    ground: (Vec3, Quat),
    stand: (Vec3, Quat),
    progress: f32,
}

fn unique<T>(mut matches: impl Iterator<Item = T>) -> Option<T> {
    let item = matches.next()?;
    matches.next().is_none().then_some(item)
}

fn sample(region: &AgentBuffer, report: CycleReport) -> Option<TransferSample> {
    let transfer = report.transfer?;
    let station = match report.phase {
        "mount" => 0,
        "dismount" => 1,
        _ => return None,
    };
    let progress = if station == 0 { report.progress } else { 1. - report.progress };
    if !report.active || report.riding || !report.parked || report.owner == ID_NONE
        || report.bike == ID_NONE || report.speed != 0.
        || !matches!(transfer.side, -1. | 1.) || !(0. ..=1.).contains(&transfer.progress)
        || (progress - transfer.progress).abs() > 1e-7 || !progress.is_finite()
        || !report.metres.is_finite() || report.metres < 0.
        || !transfer.standing_yaw.is_finite() || !report.yaw.is_finite()
        || !report.position.iter().chain(transfer.standing_feet.iter()).all(|x| x.is_finite())
        || !region.origin.iter().all(|x| x.is_finite())
    {
        return None;
    }
    let [sx,sz] = report.stands[station];
    if transfer.standing_feet != [sx,report.position[1],sz] { return None; }
    let body = unique(region.vehicles.iter().filter(|v| v.id == report.bike))?;
    let owner = unique(region.vehicle_rich.iter().filter(|v| v.vehicle_id == report.bike))?;
    let walker_id = eo_sim::life::RESIDENT_WALKER_ID_BASE.checked_add(report.owner)?;
    let walker = unique(region.walkers.iter().filter(|w| w.id == walker_id))?;
    let person = unique(region.npc_rich.iter().filter(|p| p.citizen_id == report.owner))?;
    if body.kind != KIND_BICYCLE || body.flags & FLAG_PARKED == 0 || body.speed != 0.
        || body.vehicle_surface_y()? != report.position[1] as f32 as f64
        || body.heading != report.yaw as f32 || body.anim != report.metres as f32
        || owner.owner_citizen_id != report.owner || !owner.parked || owner.seated_driver_citizen_id != ID_NONE
        || person.walker_id != walker_id || person.avatar_override != owner.driver_avatar_override
        || person.body_kind != NpcBodyKind::Adult || person.held_prop != HeldPropKind::None
        || person.interaction.is_some() || person.car_access != CarAccessPhase::None
        || person.visibility != 1. || walker.kind < KIND_WALKER_BASE
        || !walker.heading.is_finite() || !walker.speed.is_finite()
    {
        return None;
    }
    let local = |pos: [f64;3]| Vec3::new(
        (pos[0]-region.origin[0]) as f32, pos[1] as f32, (pos[2]-region.origin[1]) as f32,
    );
    let bike = local(report.position);
    let stand = local(transfer.standing_feet);
    let ground = Vec3::from(walker.pos);
    let heading = Quat::from_rotation_y(body.heading);
    let expected = heading * Vec3::X * (transfer.side as f32 * 0.90);
    let t = transfer.progress as f32;
    let blend = t * t * (3. - 2. * t);
    if !ground.is_finite() || !bike.is_finite() || !stand.is_finite()
        || Vec3::from(body.pos).distance(bike) > 0.001
        || (stand - bike).distance(expected) > 0.025
        || ground.distance(stand.lerp(bike, blend)) > 0.025
    {
        return None;
    }
    let origin = Vec3::new(region.origin[0] as f32, 0., region.origin[1] as f32);
    Some(TransferSample {
        walker: walker_id, avatar: owner.driver_avatar_override,
        ground: (origin + ground, Quat::from_rotation_y(walker.heading)),
        stand: (origin + stand, Quat::from_rotation_y(transfer.standing_yaw as f32)),
        progress: t,
    })
}

/// Interpolate the same two packed matrices as agents_common.wgsl. The
/// contact pass operates on copies, leaving the baked clips untouched.
fn rider_rows(lib: &Library, rider: &GpuAgent) -> Option<Vec<[f32;4]>> {
    let model = lib.models.get(rider.model as usize)?;
    let count = lib.meta.clip_frames[3];
    if model.joints as usize != LIVE_POSE_JOINTS || count == 0 || !rider.clip_phase.is_finite() { return None; }
    let phase = rider.clip_phase.fract() * count as f32;
    let frame = phase.floor() as u32;
    let at = |f: u32| (model.skeleton as usize
        + (lib.meta.clip_base[3] as usize + (f % count) as usize) * LIVE_POSE_JOINTS) * 3;
    let n = LIVE_POSE_JOINTS * 3;
    let lo = at(frame);
    let hi = at(frame + 1);
    let a = lib.bones.get(lo..lo+n)?;
    let b = lib.bones.get(hi..hi+n)?;
    let mut rows = vec![[0.;4];HERO_MAX_JOINTS * 3];
    for (i, row) in rows[..n].iter_mut().enumerate() {
        *row = glam::Vec4::from(a[i]).lerp(b[i].into(), phase.fract()).to_array();
    }
    for joint in rows[n..].chunks_exact_mut(3) {
        joint.copy_from_slice(&[glam::Vec4::X.to_array(), glam::Vec4::Y.to_array(), glam::Vec4::Z.to_array()]);
    }
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::{life::cycle::Transfer, output::AgentInstance};

    fn station() -> (AgentBuffer, CycleReport) {
        let owner = 247;
        let bike = 1744830711;
        let walker = eo_sim::life::RESIDENT_WALKER_ID_BASE + owner;
        let mut region = AgentBuffer { origin: [100_000., 0.], ..Default::default() };
        let yaw = std::f64::consts::FRAC_PI_2;
        let report = CycleReport {
            owner, bike, phase:"mount", progress:0.5, riding:false, blocked:None,
            stands:[[100_000.,3.6],[100_000.,3.6]], position:[100_000.,0.,4.5], arc:10.,
            speed:0., yaw, metres:0., completed:0, target:1, active:true, parked:true,
            transfer:Some(Transfer { progress:0.5, side:1., standing_yaw:0., standing_feet:[100_000.,0.,3.6] }),
            wait_s:0., timed_out:false,
        };
        region.vehicles.push(AgentInstance { id:bike, kind:KIND_BICYCLE, pos:[0.,0.,4.5],
            heading:yaw as f32, flags:FLAG_PARKED | FLAG_SURFACE_Y, ..Default::default() });
        region.vehicle_rich.push(VehicleRichState { vehicle_id:bike, owner_citizen_id:owner,
            parked:true, ..Default::default() });
        region.walkers.push(AgentInstance { id:walker, kind:KIND_WALKER_BASE, pos:[0.,0.,4.05],
            heading:yaw as f32, ..Default::default() });
        region.npc_rich.push(NpcRichState { walker_id:walker, citizen_id:owner, ..Default::default() });
        region.cycle = Some((region.step, region.time, report));
        (region, report)
    }

    fn ride() -> (AgentBuffer, CycleReport) {
        let (mut region, mut report) = station();
        report.phase = "ride";
        report.parked = false;
        report.riding = true;
        report.transfer = None;
        report.speed = 1.3;
        report.metres = 1.5;
        region.walkers.clear();
        region.npc_rich.clear();
        region.vehicle_rich[0].parked = false;
        region.vehicle_rich[0].seated_driver_citizen_id = report.owner;
        region.vehicles[0].flags &= !FLAG_PARKED;
        region.vehicles[0].speed = report.speed as f32;
        region.vehicles[0].anim = report.metres as f32;
        region.cycle = Some((region.step, region.time, report));
        (region, report)
    }

    #[test]
    fn only_the_current_publication_may_supply_a_pose() {
        let (mut region, report) = station();
        region.step = 42;
        region.time = 2.;
        region.cycle = Some((42, 2., report));
        let mut frame = Frame { time:2., steps:42, regions:vec![region], ..Default::default() };
        assert!(reports(&frame, false, None).is_empty());
        assert_eq!(reports(&frame, true, None), vec![(0, report)]);
        assert_eq!(reports(&frame.clone(), false, Some((0, report))), vec![(0, report)]);
        assert!(reports(&frame, true, Some((1, report))).is_empty());
        let mut previous = report;
        previous.progress = 0.25;
        assert!(reports(&frame, true, Some((0, previous))).is_empty());
        frame.regions[0].step += 1;
        assert!(reports(&frame, true, None).is_empty());
        frame.regions[0].step -= 1;
        frame.time += 1. / 60.;
        assert!(reports(&frame, true, None).is_empty());
        frame.time = 2.;
        frame.regions[0].cycle = None;
        assert!(reports(&frame, true, Some((0, report))).is_empty());
    }

    #[test]
    fn a_seated_rider_needs_one_matching_bike_and_no_walking_twin() {
        let (mut region, report) = ride();
        assert_eq!(seated_owner(&region, report), Some(region.vehicle_rich[0].driver_avatar_override));
        region.vehicle_rich[0].seated_driver_citizen_id = ID_NONE;
        assert!(seated_owner(&region, report).is_none());
        region.vehicle_rich[0].seated_driver_citizen_id = report.owner;
        region.vehicles[0].anim += 0.1;
        assert!(seated_owner(&region, report).is_none());
        region.vehicles[0].anim = report.metres as f32;
        region.walkers.push(station().0.walkers[0]);
        assert!(seated_owner(&region, report).is_none());
        region.walkers.clear();
        region.vehicles.push(region.vehicles[0]);
        assert!(seated_owner(&region, report).is_none());
    }

    #[test]
    fn reports_match_same_region_identity_and_ground() {
        let (mut region, mut report) = station();
        let mount = sample(&region, report).unwrap();
        assert_eq!(mount.ground.0,Vec3::new(100_000.,0.,4.05));
        report.phase = "dismount";
        report.blocked = Some("blocked_mount");
        let held = sample(&region, report).unwrap();
        assert_eq!(mount.ground,held.ground);
        assert_eq!(mount.stand,held.stand);
        report.progress = 0.25;
        assert!(sample(&region, report).is_none(), "stale progress");
        report.progress = 0.5;
        region.walkers[0].pos[2] = 3.6;
        assert!(sample(&region, report).is_none(), "different position");
        region.walkers[0].pos[2] = 4.05;
        region.vehicle_rich[0].seated_driver_citizen_id = report.owner;
        assert!(sample(&region, report).is_none(), "duplicate seated resident");
    }

    #[test]
    fn missing_or_ambiguous_markers_keep_ordinary_feed() {
        let (mut region, mut report) = station();
        let original = report.transfer.take();
        assert!(sample(&region, report).is_none());
        report.transfer = original;
        report.phase = "ride";
        assert!(sample(&region, report).is_none());
        report.phase = "mount";
        region.npc_rich.push(region.npc_rich[0]);
        assert!(sample(&region, report).is_none());
        region.npc_rich.pop();
        region.vehicles[0].flags &= !FLAG_SURFACE_Y;
        assert!(sample(&region, report).is_none());
    }

    #[test]
    fn packed_pose_copy_interpolates_without_touching_source() {
        let mut lib = Library::default();
        lib.models.push(crate::GpuModel { joints:55, skeleton:1, ..Default::default() });
        lib.meta.clip_frames[3] = 2;
        lib.meta.clip_base[3] = 1;
        lib.bones.resize((1 + 3*55)*3, [0.;4]);
        lib.bones[(1 + 55)*3] = [1.,2.,3.,4.];
        lib.bones[(1 + 2*55)*3] = [3.,4.,5.,6.];
        let rider = GpuAgent { clip_phase:0.25, ..Default::default() };
        let mut pose = rider_rows(&lib, &rider).unwrap();
        assert_eq!(pose[0], [2.,3.,4.,5.]);
        pose[0] = [0.;4];
        assert_eq!(lib.bones[(1 + 55)*3], [1.,2.,3.,4.]);
        lib.bones.pop();
        assert!(rider_rows(&lib,&rider).is_none());
    }

    #[test]
    #[ignore = "requires the verified generated cast, motion sources and commuter assets"]
    fn verified_transfer_replaces_only_its_own_admitted_slot() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let lib = Arc::new(Library::cook_cycle_sample(&root).unwrap());
        let (region, report) = station();
        let frame = Frame { regions:vec![region], ..Default::default() };
        let mut feeder = Feeder::new(lib, Ground::Flat, None, 42).unwrap();
        feeder.hero.live_pose = true;
        feeder.context.cam_pos = [100_000.,1.,5.];
        let mut standard = Vec::new();
        feeder.build(&frame, &mut standard);
        assert_eq!(feeder.walker_slots.len(),1);
        let mut transfer = Vec::new();
        feeder.build_with_cycle_report(&frame,&mut transfer,0,report);
        assert_eq!(transfer.len(),standard.len());
        assert_eq!(transfer[0],standard[0]);
        assert_eq!(transfer[1].model,standard[1].model);
        assert_eq!(transfer[1].color,standard[1].color);
        assert_eq!(transfer[1].scale,standard[1].scale);
        assert_eq!(feeder.hero_output.crowd_dedup_indices,vec![1]);
        assert!(feeder.walker_slots.is_empty());
        assert!(transfer[1].pos[1] > 0.3);
        assert_eq!(feeder.hero_output.instances[0].pos_scale[..3],transfer[1].pos);
        let pair = feeder.cycle_pairs[0];
        assert_eq!(pair.bike_id, u64::from(report.bike));
        assert_eq!(pair.rider_id, u64::from(eo_sim::life::RESIDENT_WALKER_ID_BASE + report.owner));
        let mut resumed = Vec::new();
        feeder.build(&frame,&mut resumed);
        assert_eq!(feeder.walker_slots.len(),1);
        assert_eq!(resumed.len(),standard.len());
        assert!(feeder.cycle_pairs.is_empty());

        feeder.set_cycle_presentation(true);
        feeder.separate = true;
        let (region, _) = ride();
        let mut frame = Frame { regions:vec![region], ..Default::default() };
        let mut near = Vec::new();
        feeder.build(&frame, &mut near);
        assert_eq!(feeder.cycle_pairs, vec![pair]);
        assert_eq!(feeder.hero_output.crowd_dedup_indices, vec![1]);
        let rows = feeder.hero_output.live_bones.clone();
        feeder.context.cam_pos = [100_000.,1.,100.];
        let mut far = Vec::new();
        feeder.build(&frame, &mut far);
        assert_eq!(near, far);
        assert!(feeder.cycle_pairs.is_empty());
        assert!(feeder.hero_output.instances.is_empty());
        feeder.context.cam_pos = [100_000.,1.,5.];
        let mut again = Vec::new();
        feeder.build(&frame, &mut again);
        assert_eq!(again, near);
        assert_eq!(feeder.cycle_pairs, vec![pair]);
        assert_eq!(feeder.hero_output.live_bones, rows);
        frame.regions[0].step += 1;
        feeder.build(&frame, &mut Vec::new());
        assert!(feeder.cycle_pairs.is_empty());
        assert!(feeder.hero_output.instances.is_empty());
        frame.regions[0].step -= 1;
        frame.regions[0].vehicle_rich[0].seated_driver_citizen_id = ID_NONE;
        let mut bare = Vec::new();
        feeder.build(&frame, &mut bare);
        assert_eq!(bare.len(), 1);
        assert!(feeder.cycle_pairs.is_empty());
        assert!(feeder.hero_output.instances.is_empty());
    }
}

pub(super) struct Ride {
    pair: CyclePair,
    rows: Vec<[f32;4]>,
}

impl Feeder {
    fn cycle_capable(&self) -> bool {
        self.hero.live_pose && self.lib.meta.vehicle_poses && self.lib.generator.is_some()
            && self.lib.meta.metahuman_actor.is_none() && self.lib.human_dna.is_none()
    }

    /// The simulator has already checked support and separation at the
    /// station. A footway projection would eject the mounting walker from
    /// the bike lane before the transfer solver can reach its saddle.
    pub(super) fn transfer_keys(&self, frame: &Frame, cycles: &[(usize, CycleReport)], cam: Vec3) -> Vec<u64> {
        if cycles.is_empty() || !self.cycle_capable() || self.lib.meta.bicycle.is_none() {
            return Vec::new();
        }
        cycles.iter().filter_map(|&(region, report)| {
            let data = sample(frame.regions.get(region)?, report)?;
            (data.ground.0.distance(cam) <= self.hero.live_radius_m.max(4.)).then_some(key(region, data.walker))
        }).collect()
    }

    /// Reserve an ordinary live slot only after solving the actual rider.
    /// The baked cyclist remains the fallback if the camera or budget
    /// excludes this request. Never add another draw instance.
    pub(super) fn admit_cycle_rider(&self, frame: &Frame, out: &[GpuAgent], region: usize,
        report: CycleReport, cam: Vec3, pending: &mut Vec<PendingPerson>) -> Option<Ride>
    {
        if !self.cycle_capable() { return None; }
        let lib = &self.lib;
        let bike = lib.meta.bicycle.as_ref()?;
        let source = frame.regions.get(region)?;
        let avatar = seated_owner(source, report)?;
        let rider_id = key(region, eo_sim::life::RESIDENT_WALKER_ID_BASE.checked_add(report.owner)?);
        let bike_id = key(region, report.bike);
        let vehicle = unique(self.vehicle_slots.iter().filter(|v| v.id == bike_id))?;
        // emit_cyclist emits the rider immediately after this vehicle.
        let rider_index = vehicle.index.checked_add(1)?;
        let body = out.get(vehicle.index)?;
        let rider = out.get(rider_index)?;
        let person = Person::resident(lib, region, report.owner, avatar);
        let (model, pool) = self.citizen_person_model(lib, person, false)?;
        let citizen_key = u64::from(person.outfit & 0xffffff);
        let saddle = Vec3::from(body.pos) + Quat::from_array(body.rot) * Vec3::from(bike.anchors.saddle);
        if body.model != bike.index || body.clip != crate::bicycle::VEHICLE_CLIP
            || !body.steer.is_finite() || !body.clip_phase.is_finite()
            || !saddle.is_finite() || !cam.is_finite() || cam.distance(saddle) > self.hero.live_radius_m.max(4.)
            || rider.model != model || rider.color != person.outfit || rider.scale != person.driver_scale(lib, pool)
            || rider.clip != crate::bicycle::RIDING_CLIP || rider.pos != saddle.to_array()
            || rider.rot != body.rot || rider.steer != body.steer
            || pending.iter().any(|p| p.citizen_key == citizen_key || p.agent_index == rider_index)
            || self.walker_slots.iter().any(|w| w.id == rider_id)
        {
            return None;
        }
        let mut rows = rider_rows(lib, rider)?;
        RiderFit::new(lib, model).ok()?.apply(rider, body, &mut rows).ok()?;
        pending.push(PendingPerson {
            citizen_key, agent_index:rider_index, rich:None, region_origin:source.origin,
            seated_wheel_local:None, seated_steer_rad:0., dna:None, pose_override:None,
        });
        Some(Ride { pair:CyclePair { bike_id, rider_id, bike_index:vehicle.index, rider_index }, rows })
    }

    fn cycle_slot(&self, index: usize) -> Option<usize> {
        let (slot, inst) = unique(self.hero_output.instances.iter().enumerate()
            .filter(|(_,i)| i.mesh_slice[3] as usize == index))?;
        let end = (slot + 1) * HERO_MAX_JOINTS * 3;
        (inst.rig_info[0] as usize == slot && inst.rig_info[1] as usize == LIVE_POSE_JOINTS
            && inst.rig_info[2] == u32::MAX && inst.mesh_slice[1] != 0
            && self.hero_output.live_bones.len() >= end
            && self.hero_output.crowd_dedup_indices.contains(&(index as u32))).then_some(slot)
    }

    pub(super) fn apply_cycle_ride(&mut self, ride: Ride) {
        let Some(slot) = self.cycle_slot(ride.pair.rider_index) else { return };
        let start = slot * HERO_MAX_JOINTS * 3;
        self.hero_output.live_bones[start..start + ride.rows.len()].copy_from_slice(&ride.rows);
        self.cycle_pairs.push(ride.pair);
    }

    pub(super) fn apply_cycle_transfer(&mut self, frame: &Frame, out: &mut [GpuAgent], region: usize, report: CycleReport) {
        if let Some((walker, rider, slot, rows, pair)) = self.transfer_pose(frame, out, region, report) {
            let instance = &mut self.hero_output.instances[slot];
            let index = instance.mesh_slice[3] as usize;
            let start = slot * HERO_MAX_JOINTS * 3;
            self.hero_output.live_bones[start..start+rows.len()].copy_from_slice(&rows);
            instance.pos_scale = Vec3::from(rider.pos).extend(rider.scale).to_array();
            instance.rot = rider.rot;
            out[index] = rider;
            // The live instance now owns the body. Prevent later on-foot
            // corrections from pushing it off the pedal or into the saddle.
            self.walker_slots.remove(walker);
            self.cycle_pairs.push(pair);
        }
    }

    fn transfer_pose(&self, frame: &Frame, out: &[GpuAgent], region: usize, report: CycleReport)
        -> Option<(usize, GpuAgent, usize, Vec<[f32;4]>, CyclePair)>
    {
        let lib = &self.lib;
        if !self.cycle_capable() { return None; }
        let bike = lib.meta.bicycle.as_ref()?;
        let data = sample(frame.regions.get(region)?, report)?;
        let vehicle = unique(self.vehicle_slots.iter().filter(|v| v.id == key(region, report.bike)))?;
        let (walker, slot) = unique(self.walker_slots.iter().enumerate().filter(|(_,w)| w.id == key(region, data.walker)))?;
        if slot.held.is_some() || slot.action.is_some() || self.context.struck.contains(&slot.id)
            || self.bag_slots.iter().any(|b| b.owner == slot.index)
            || self.dog_slots.iter().any(|d| d.owner_index == slot.index)
        {
            return None;
        }
        let body = out.get(vehicle.index)?;
        let agent = out.get(slot.index)?;
        let resident = Person::resident(lib, region, report.owner, data.avatar);
        let (model, pool) = self.citizen_person_model(lib, resident, false)?;
        if body.model != bike.index || body.clip != crate::bicycle::VEHICLE_CLIP
            || body.steer.abs() > 0.001 || !body.steer.is_finite()
            || !body.clip_phase.is_finite() || body.speed != 0.
            || agent.model != model || agent.color != resident.outfit
            || agent.scale != resident.driver_scale(lib, pool)
            || (Vec3::from(agent.pos) - data.ground.0).length() > 0.025
        {
            return None;
        }
        let slot_index = self.cycle_slot(slot.index)?;
        let origin = Vec3::from(body.pos) + Quat::from_array(body.rot) * Vec3::from(bike.anchors.saddle);
        let mut rider = GpuAgent { pos: origin.to_array(), rot: body.rot, model,
            scale: agent.scale, color: agent.color, flags: agent.flags, ..Default::default() };
        if !Posture::Pedal(body.clip_phase / std::f32::consts::TAU).apply(lib, &mut rider) {
            return None;
        }
        bike.steer_rider(&mut rider, body.steer);
        let mut rows = rider_rows(lib, &rider)?;
        let fit = RiderFit::new(lib, model).ok()?;
        fit.apply(&rider, body, &mut rows).ok()?;
        fit.transfer(lib, body, &mut rider, &mut rows, data.ground, data.stand, data.progress).ok()?;
        let pair = CyclePair { bike_id:vehicle.id, rider_id:slot.id, bike_index:vehicle.index, rider_index:slot.index };
        Some((walker, rider, slot_index, rows, pair))
    }
}
