//! A DNA passenger uses the same identity and facial animation pool as the
//! crowd. Pose the single local passenger at the camera's instant so even
//! a delayed simulation frame cannot move the hand off the carriage pole.

use super::{GpuAgent, Library, PlayerVisual};
use eo_agents::{
    AGENT_PLAYER, AGENT_RAIL_RIDER, HERO_MAX_JOINTS, HERO_MAX_SLOTS, HERO_MORPH_WEIGHTS,
    HeroFrameOutput,
    feed::FeedContext,
    human_dna::CitizenDna,
    pose_pool::{BipPose, LiveHeroRequest, LivePosePool, sample_agent_base_pose},
};
use std::sync::Arc;

pub(super) fn resolve(lib: &Library, preset: Option<usize>, seed: u64) -> Option<CitizenDna> {
    let catalog = lib.human_dna.as_ref()?;
    match preset {
        Some(i) => catalog.resolve_preset(i),
        None => catalog.resolve_seed(seed),
    }
}

// AGENT_PLAYER is also set on handsets, props and the player's vehicles.
pub(super) fn feed_player(lib: &Library, a: &GpuAgent) -> bool {
    a.flags & AGENT_PLAYER != 0 && lib.meta.people_models.contains(&a.model)
}

// A worker can finish between set_player_entry and pump. Keep all the
// published walker and hero indices valid across both sides of a transfer.
pub(super) fn append(
    lib: &Library,
    base: &mut Vec<GpuAgent>,
    extras: &[GpuAgent],
    feed_owns_player: bool,
) -> Option<usize> {
    let mut stale = None;
    if let Some(index) = base.iter().position(|a| feed_player(lib, a)) {
        if feed_owns_player {
            base.extend(
                extras
                    .iter()
                    .filter(|a| {
                        a.flags & AGENT_PLAYER == 0
                            || !lib
                                .models
                                .get(a.model as usize)
                                .is_some_and(|m| m.class == eo_agents::CLASS_PERSON)
                    })
                    .copied(),
            );
            return None;
        }
        base[index].scale = 0.;
        stale = Some(index);
    }
    base.extend_from_slice(extras);
    stale
}

#[derive(Default)]
pub(crate) struct Passenger {
    pool: LivePosePool,
    pub(super) current: Option<(CitizenDna, Option<Arc<BipPose>>, f64)>,
}

impl Passenger {
    pub(crate) fn stage(&mut self, visual: &PlayerVisual) {
        self.current = visual
            .dna
            .map(|dna| (dna, visual.last_hero_pose.clone(), visual.time));
    }

    pub(crate) fn evaluate(
        &mut self,
        lib: &Library,
        agents: &[GpuAgent],
        context: FeedContext,
        strands: bool,
    ) -> Option<HeroFrameOutput> {
        let (dna, live, time) = self.current.as_ref()?;
        let flags = AGENT_PLAYER | AGENT_RAIL_RIDER;
        let index = agents.iter().position(|a| {
            a.flags & flags == flags
                && a.scale > 0.
                && lib
                    .models
                    .get(a.model as usize)
                    .is_some_and(|m| m.class == eo_agents::CLASS_PERSON)
        })?;
        // The compact rig is a mesh-header clone. The original DNA model
        // owns the face tables, wardrobe, grooms and baked sitting clips.
        let body = GpuAgent {
            model: dna.model,
            ..agents[index]
        };
        let sampled;
        let pose = if let Some(pose) = live.as_deref() {
            pose
        } else {
            let person = lib
                .meta
                .people_models
                .iter()
                .position(|&m| m == dna.model)?;
            let motion = &lib.meta.motion;
            let bind = motion
                .group_bind
                .get(*motion.person_group.get(person)? as usize)?;
            sampled = sample_agent_base_pose(lib, &body, bind)?;
            &sampled
        };
        let request = LiveHeroRequest {
            citizen_key: dna.seed,
            agent_index: index as u32,
            agent: &body,
            rich: None,
            region_origin: [0.; 2],
            dist_to_cam: 0.,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: context.ev100,
            cold_fog: context.cold_fog,
            rain_wetness: 0.,
            wind_world: glam::Vec3::ZERO,
            dna: Some(*dna),
            emit_strands: strands,
            pose_override: Some(pose),
        };
        self.pool.max_slots = 1;
        let (frame, _) = self
            .pool
            .evaluate(lib, &[request], *time, |_, _| body.pos[1] as f64);
        (!frame.instances.is_empty()).then_some(frame)
    }
}

// Keep the local hero first and reuse the feed's nearest-first order for
// every other slot. An overflow citizen retains their compact crowd body.
pub(super) fn compose(
    mut frame: HeroFrameOutput,
    feed: Option<&HeroFrameOutput>,
    stale: Option<usize>,
) -> HeroFrameOutput {
    let Some(feed) = feed else { return frame };
    const ROWS: usize = HERO_MAX_JOINTS * 3;
    let more = feed
        .instances
        .len()
        .min(HERO_MAX_SLOTS.saturating_sub(frame.instances.len()));
    frame.instances.reserve(more);
    frame.live_bones.reserve(more * ROWS);
    frame.morph_weights.reserve(more * HERO_MORPH_WEIGHTS);
    frame.crowd_dedup_indices.reserve(more);
    frame.strand_instances.reserve(feed.strand_instances.len());
    let mut offsets = [None; HERO_MAX_SLOTS];
    let mut vertices = frame.instances.first().map_or(0, |i| i.mesh_slice[1]);
    for mut inst in feed.instances.iter().copied() {
        if frame.instances.len() >= HERO_MAX_SLOTS {
            break;
        }
        if Some(inst.mesh_slice[3] as usize) == stale {
            continue;
        }
        let slot = inst.rig_info[0] as usize;
        let dst = frame.instances.len() as u32;
        offsets[slot] = Some(dst);
        inst.rig_info[0] = dst;
        inst.mesh_slice[2] = vertices;
        vertices += inst.mesh_slice[1];
        frame
            .live_bones
            .extend_from_slice(&feed.live_bones[slot * ROWS..(slot + 1) * ROWS]);
        frame.morph_weights.extend_from_slice(
            &feed.morph_weights[slot * HERO_MORPH_WEIGHTS..(slot + 1) * HERO_MORPH_WEIGHTS],
        );
        frame.crowd_dedup_indices.push(inst.mesh_slice[3]);
        frame.instances.push(inst);
    }
    for mut groom in feed.strand_instances.iter().copied() {
        if let Some(id) = offsets[groom.hero_slot as usize] {
            groom.hero_slot = id;
            frame.strand_instances.push(groom);
        }
    }
    frame
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::{CLASS_PERSON, GpuModel, HeroInstanceData, HeroStrandInstance};

    fn heroes(indices: &[u32]) -> HeroFrameOutput {
        let mut frame = HeroFrameOutput::default();
        for (i, &index) in indices.iter().enumerate() {
            let value = index as f32 + 1.;
            frame.instances.push(HeroInstanceData {
                mesh_slice: [12, 50, 50 * i as u32, index],
                rig_info: [i as u32, 55, index + 10, index + 20],
                eye_target: [value; 4],
                ..Default::default()
            });
            frame.crowd_dedup_indices.push(index);
            frame.live_bones.extend([[value; 4]; HERO_MAX_JOINTS * 3]);
            frame.morph_weights.extend([value; HERO_MORPH_WEIGHTS]);
            frame.strand_instances.push(HeroStrandInstance {
                hero_slot: i as u32,
                groom_id: index + 30,
                ..Default::default()
            });
        }
        frame
    }

    #[test]
    fn rail_identity_retains_faces_and_phones_across_late_feed_handoffs() {
        let mut lib = Library::default();
        lib.meta.people_models = vec![1];
        lib.models = vec![GpuModel::default(); 3];
        lib.models[1].class = CLASS_PERSON;
        lib.models[2].class = CLASS_PERSON; // private live clone
        let phone = GpuAgent {
            model: 0,
            flags: AGENT_PLAYER,
            scale: 1.,
            ..Default::default()
        };
        let old = GpuAgent {
            model: 1,
            pos: [5., 0., 3.],
            ..phone
        };
        let passenger = GpuAgent {
            flags: AGENT_PLAYER | AGENT_RAIL_RIDER,
            model: 2,
            pos: [10., 0., 6.],
            ..old
        };
        let citizen = GpuAgent { flags: 0, ..old };
        let feed = vec![phone, old, citizen];
        let faces = heroes(&[1, 2]);
        assert!(!feed_player(&lib, &phone));

        // The movement worker is still publishing the street player. Board
        // immediately, then hide in first person before a new packet arrives.
        for visible in [true, false, true] {
            let mut list = feed.clone();
            let extras = if visible { vec![passenger] } else { vec![] };
            let retired = append(&lib, &mut list, &extras, false);
            let frame = compose(
                if visible { heroes(&[3]) } else { heroes(&[]) },
                Some(&faces),
                retired,
            );
            assert_eq!(list[0], phone);
            assert_eq!(list[1].scale, 0.);
            assert_eq!(list[2], citizen);
            if visible {
                assert_eq!(list[3], passenger);
            }
            assert_eq!(
                frame.crowd_dedup_indices,
                if visible { vec![3, 2] } else { vec![2] }
            );
            assert_eq!(frame.instances.len(), 1 + usize::from(visible));
            for (slot, inst) in frame.instances.iter().enumerate() {
                let index = inst.mesh_slice[3];
                let value = index as f32 + 1.;
                assert_eq!(inst.rig_info, [slot as u32, 55, index + 10, index + 20]);
                assert_eq!(inst.eye_target, [value; 4]);
                assert_eq!(frame.live_bones[slot * HERO_MAX_JOINTS * 3], [value; 4]);
                assert_eq!(frame.morph_weights[slot * HERO_MORPH_WEIGHTS], value);
                assert_eq!(frame.strand_instances[slot].hero_slot, slot as u32);
                assert_eq!(frame.strand_instances[slot].groom_id, index + 30);
            }
        }
        // The first post-exit feed can arrive after the fallback was built.
        let mut on_land = feed.clone();
        assert_eq!(append(&lib, &mut on_land, &[old], true), None);
        assert_eq!(on_land, feed);
        let mut no_feed = vec![phone];
        assert_eq!(append(&lib, &mut no_feed, &[old], true), None);
        assert_eq!(no_feed, vec![phone, old]);
    }

    #[test]
    fn rail_identity_never_overflows_the_live_budget() {
        let crowd = heroes(&(0..HERO_MAX_SLOTS as u32).collect::<Vec<_>>());
        let frame = compose(heroes(&[100]), Some(&crowd), None);
        assert_eq!(frame.instances.len(), HERO_MAX_SLOTS);
        assert_eq!(frame.live_bones.len(), HERO_MAX_SLOTS * HERO_MAX_JOINTS * 3);
        assert_eq!(
            frame.morph_weights.len(),
            HERO_MAX_SLOTS * HERO_MORPH_WEIGHTS
        );
        assert_eq!(frame.strand_instances.len(), HERO_MAX_SLOTS);
        assert_eq!(frame.crowd_dedup_indices[0], 100);
        assert!(
            !frame
                .crowd_dedup_indices
                .contains(&(HERO_MAX_SLOTS as u32 - 1))
        );
    }
}
