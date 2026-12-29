// SPDX-License-Identifier: Apache-2.0
//! Named, local-only fitted portraits. Never choose a resident by proximity,
//! a transient draw index, a wardrobe hash or a source model number.

use crate::{library::Library, pose_pool::LIVE_POSE_JOINTS};
use anyhow::{Context, Result, ensure};
use eo_sim::life::{RESIDENT_VEHICLE_ID_BASE, RESIDENT_WALKER_ID_BASE};
use std::collections::{BTreeMap, BTreeSet};

const MANIFEST: &str = "4a0bb489a2e5991f20066a0b5304c58e9c9b895837804e0433b7eef6591f2e16";
const INDEX: &str = "9eb3bd9f6e0191080e0a903ecb431230d732f3a1c464d5e94c900eaa47d025ec";

#[derive(Clone, Copy, Debug)]
pub(super) struct Assignment {
    pub model: u32,
    pub pool: usize,
    pub scale: f32,
}

/// Runtime-only mapping installed after the verified group cook. A missing
/// mapping keeps the original inspection and generated population paths.
#[derive(Clone, Debug, Default)]
pub struct ResidentCast(BTreeMap<u32, Assignment>);

impl ResidentCast {
    pub(super) fn get(&self, region: usize, citizen: u32) -> Option<Assignment> {
        if region != 0 { return None; }
        self.0.get(&citizen).copied()
    }

    pub(super) fn is_empty(&self) -> bool { self.0.is_empty() }

    pub(super) fn contains_model(&self, model: u32) -> bool {
        self.0.values().any(|a| a.model == model)
    }
}

fn validate_requests(pairs: &[(u32, usize)]) -> Result<()> {
    ensure!((1..=3).contains(&pairs.len()), "expected one to three named portraits");
    let mut citizens = BTreeSet::new();
    let mut slots = BTreeSet::new();
    for &(id, slot) in pairs {
        ensure!(id < RESIDENT_VEHICLE_ID_BASE - RESIDENT_WALKER_ID_BASE && citizens.insert(id),
            "invalid or duplicate resident {id}");
        ensure!(matches!(slot, 1 | 3 | 5) && (pairs.len() > 1 || slot == 1) && slots.insert(slot),
            "unsupported or duplicate portrait slot {slot}");
    }
    Ok(())
}

impl Library {
    /// Assign every verified, styled grp24b portrait exactly once, by its
    /// original one-based source slot. The caller checks enrolled residents;
    /// the feed still requires a matching local adult or owned vehicle.
    pub fn bind_resident_portraits(mut self, pairs: &[(u32, usize)]) -> Result<Self> {
        validate_requests(pairs)?;
        ensure!(self.resident_cast.is_empty(), "resident portraits already bound");
        let generator = self.generator.context("named portraits require a generated wardrobe")?;
        let cast = self.meta.metahuman_actor.as_ref().context("missing measured group")?;
        ensure!(cast.manifest_sha256 == MANIFEST && cast.portrait_model().is_some()
            && cast.models.len() == pairs.len()
            && (pairs.len() == 1 || cast.measured_portraits().count() == pairs.len())
            && !self.meta.people_models.is_empty() && self.human_dna.is_none(),
            "expected a complete, separate grp24b group");
        let mut assignments = BTreeMap::new();
        let mut models = BTreeSet::new();
        for &(citizen, slot) in pairs {
            let (model, stature_m) = if pairs.len() == 1 {
                // The single lob install uses SelectedPortrait instead of
                // the group metadata. Verify the applied cut on LOD0 below.
                let row = cast.selected_portrait.as_ref().context("missing single portrait")?;
                ensure!(row.slot == 1 && row.requested_hair == "lob" && row.index_sha256 == INDEX
                    && cast.fit_sha256.as_deref() == Some("dab7dca1ff798a77291ca358bbf246281d9e95f9c995072f99378aca86db5e9e"),
                    "unexpected single portrait source");
                (cast.models[0], cast.stature_m.context("missing fitted stature")?)
            } else {
                let portrait = cast.measured_portrait(slot).context("missing resident portrait slot")?;
                ensure!(portrait.index_sha256 == INDEX && portrait.applied_hair == portrait.requested_hair
                    && portrait.applied_hair != "source", "unverified hair for slot {slot}");
                (portrait.model, portrait.stature_m)
            };
            let hero = self.meta.hero_models.iter().find(|h| h.model == model)
                .context("missing fitted hero")?;
            let base = hero.base_vertex as usize;
            let extras = self.hero_extra.get(base..base + hero.vertex_count as usize)
                .context("missing fitted surface")?;
            ensure!(extras.iter().any(|e| matches!(e.attrs, [crate::HERO_GROOM_LOCK, _, _, 0x86]))
                && cast.models.contains(&model) && models.insert(model) && !self.meta.people_models.contains(&model)
                && self.meta.player_model != model && !self.meta.child_models.contains(&model)
                && !self.meta.hero_cast_models.contains(&model)
                && self.models.get(model as usize).is_some_and(|m| m.class == crate::CLASS_PERSON
                    && m.meshes.iter().all(|&i| self.meshes.get(i as usize).is_some()))
                && cast.actor_bind(model).is_some_and(|bind| bind.len() == LIVE_POSE_JOINTS)
                && cast.knee_rig(model).is_some() && cast.actor_lod1_sources(model).is_some(),
                "invalid styled resident model for slot {slot}");
            let outfit = generator.citizen(0, citizen);
            let pool = self.meta.generated_pool(generator, outfit);
            ensure!(self.meta.person_female(pool) == Some(!hero.is_male)
                && !self.meta.child_pools.contains(&pool), "resident {citizen} has an incompatible body");
            let height = self.meta.family_heights.get(pool).context("missing generated stature")?;
            let shape = eo_sim::rng::keyed_random(&format!("citizen-{citizen}"), "civilian-height") * 2.0 - 1.0;
            let generated_scale = ((1.0 + 0.04 * shape) * self.meta.person_scale(pool)) as f32;
            let scale = height * generated_scale / stature_m;
            ensure!(scale.is_finite() && scale > 0. && stature_m > 0.,
                "invalid fitted stature for resident {citizen}");
            assignments.insert(citizen, Assignment { model, pool, scale });
        }
        self.resident_cast = ResidentCast(assignments);
        Ok(self)
    }

    /// Lookup by local simulation identity, independent of visibility and order.
    pub fn resident_portrait_model(&self, region: usize, citizen: u32) -> Option<u32> {
        self.resident_cast.get(region, citizen).map(|a| a.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CLASS_PERSON, GpuModel, feed::{Feeder, Ground, Person}, wardrobe::Generator};
    use eo_sim::{
        output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE, NpcBodyKind, NpcRichState, VehicleRichState},
        world::Frame,
    };
    use std::{path::PathBuf, sync::Arc};

    #[test]
    fn named_residents_require_an_explicit_one_to_one_group() {
        assert!(validate_requests(&[(8,1)]).is_ok());
        assert!(validate_requests(&[(547,3),(8,1)]).is_ok());
        for bad in [vec![], vec![(8,3)], vec![(8,1),(8,3)], vec![(8,1),(547,1)],
            vec![(8,1),(547,2)], vec![(u32::MAX,1)], vec![(1 << 28,1)]] {
            assert!(validate_requests(&bad).is_err());
        }
        assert!(Library::default().bind_resident_portraits(&[(8,1)]).is_err());
    }

    fn walker(id: u32, citizen: u32, x: f32) -> (AgentInstance, NpcRichState) {
        (AgentInstance { id, kind: KIND_WALKER_BASE, pos: [x,0.,-1.], ..Default::default() },
         NpcRichState { walker_id: id, citizen_id: citizen, body_kind: NpcBodyKind::Adult,
            avatar_override: 0, visibility: 1., ..Default::default() })
    }

    fn region(ids: &[(u32,u32,f32)]) -> AgentBuffer {
        let mut region = AgentBuffer::default();
        for &(id, citizen, x) in ids {
            let (body, rich) = walker(id, citizen, x);
            region.walkers.push(body);
            region.npc_rich.push(rich);
        }
        region
    }

    #[test]
    fn named_residents_survive_reorder_reentry_and_owned_vehicle_without_ambient_bleed() {
        let mut lib = Library::default();
        lib.generator = Some(Generator::new(42));
        lib.meta.clip_seconds = [1.; 4];
        lib.models.resize(3, GpuModel { class: CLASS_PERSON, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.model_names.push("female-0".into());
        lib.meta.family_heights.push(1.7);
        lib.resident_cast = ResidentCast(BTreeMap::from([
            (8, Assignment { model: 1, pool: 0, scale: 0.98 }),
            (547, Assignment { model: 2, pool: 0, scale: 1.02 }),
        ]));
        let lib = Arc::new(lib);
        let mut feed = Feeder::new(lib.clone(), Ground::Flat, None, 42).unwrap();
        let a = RESIDENT_WALKER_ID_BASE + 8;
        let b = RESIDENT_WALKER_ID_BASE + 547;
        let mut frame = Frame { regions: vec![
            region(&[(a,8,-2.), (8,8,0.), (b,547,2.), (12,547,4.)]),
            region(&[(a,8,8.)]),
        ], ..Default::default() };
        let draw = |feed: &mut Feeder, frame: &Frame| {
            let mut out = Vec::new();
            feed.build(frame, &mut out);
            assert!(feed.portrait.is_none());
            out
        };
        let first = draw(&mut feed, &frame);
        assert_eq!(first.iter().map(|a| a.model).collect::<Vec<_>>(), [1,0,2,0,0]);
        assert_eq!(first[0].scale, 0.98);
        assert_eq!(first[0].color, lib.generator.unwrap().citizen(0,8));
        frame.time += 1.;
        frame.regions[0].walkers.reverse();
        frame.regions[0].npc_rich.retain(|r| r.citizen_id != 8);
        assert_eq!(draw(&mut feed, &frame).iter().map(|a| a.model).collect::<Vec<_>>(), [0,2,0,0,0]);
        frame.regions[0] = region(&[(b,547,2.),(a,8,-2.)]);
        frame.regions[0].npc_rich[0].body_kind = NpcBodyKind::Child;
        feed.reset_world();
        let again = draw(&mut feed, &frame);
        assert_eq!((again[0].model, again[1].model, again[1].scale), (0,1,0.98));
        let mut vehicle = VehicleRichState { owner_citizen_id: 8, seated_driver_citizen_id: 8,
            vehicle_id: RESIDENT_VEHICLE_ID_BASE + 8, ..Default::default() };
        let driver = Person::driver(&lib, 0, &vehicle);
        assert_eq!(feed.citizen_person_model(&lib, driver, false), Some((1,0)));
        assert_eq!(driver.driver_scale(&lib,0), again[1].scale);
        vehicle.owner_citizen_id = 7;
        assert_eq!(feed.citizen_person_model(&lib, Person::driver(&lib,0,&vehicle), false), Some((0,0)));
        assert_eq!(feed.citizen_person_model(&lib, Person::traffic(&lib,0,8), false), Some((0,0)));
    }

    #[test]
    #[ignore = "requires EO_GRP24B and EO_REPO_ROOT with verified motion packs"]
    fn named_residents_accept_only_the_authored_single_lob() -> Result<()> {
        let group = PathBuf::from(std::env::var_os("EO_GRP24B").context("supply EO_GRP24B")?);
        let repo = PathBuf::from(std::env::var_os("EO_REPO_ROOT").context("supply EO_REPO_ROOT")?);
        let actor = group.join("actor");
        let fit = group.join("fit");
        let plain = Library::cook_generated_sample(&repo)?.with_fitted_actor(&actor, &fit, 1)?;
        assert!(plain.bind_resident_portraits(&[(8,1)]).is_err());
        let lib = Library::cook_generated_sample(&repo)?.with_lob_actor(&actor, &fit, 1)?
            .bind_resident_portraits(&[(8,1)])?;
        let model = lib.meta.metahuman_actor.as_ref().unwrap().portrait_model().unwrap();
        assert_eq!(lib.resident_portrait_model(0,8), Some(model));
        assert_eq!(lib.resident_portrait_model(0,547), None);
        assert!(lib.bind_resident_portraits(&[(547,1)]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires EO_GRP24B and EO_REPO_ROOT with verified motion packs"]
    fn named_residents_use_distinct_live_rigs_from_the_styled_group() -> Result<()> {
        let group = PathBuf::from(std::env::var_os("EO_GRP24B").context("supply EO_GRP24B")?);
        let repo = PathBuf::from(std::env::var_os("EO_REPO_ROOT").context("supply EO_REPO_ROOT")?);
        let lib = Library::cook_generated_sample(&repo)?
            .with_styled_fitted_group(&group.join("actor"), &group.join("fit"), &[3,1])?
            .bind_resident_portraits(&[(547,3),(8,1)])?;
        let cast = lib.meta.metahuman_actor.as_ref().unwrap();
        let models = [1,3].map(|slot| cast.measured_portrait(slot).unwrap().model);
        assert_eq!(lib.resident_portrait_model(0,8), Some(models[0]));
        assert_eq!(lib.resident_portrait_model(0,547), Some(models[1]));
        assert_eq!(lib.resident_portrait_model(1,8), None);
        let lib = Arc::new(lib);
        let mut feed = Feeder::new(lib.clone(), Ground::Flat, None, 42)?;
        feed.hero.live_pose = true;
        feed.hero.max_live_slots = 3;
        feed.context.cam_planes = Some([glam::Vec4::new(0.,0.,-1.,0.); 6]);
        let frame = Frame { regions: vec![region(&[
            (8,8,0.), (RESIDENT_WALKER_ID_BASE + 547,547,-2.), (RESIDENT_WALKER_ID_BASE + 8,8,2.),
        ])], ..Default::default() };
        let mut out = Vec::new();
        feed.build(&frame, &mut out);
        assert!(feed.portrait.is_none() && !models.contains(&out[0].model));
        assert_eq!([out[2].model,out[1].model], models);
        for (index, model) in [(2,models[0]),(1,models[1])] {
            let hero = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
            let inst = feed.hero_output.instances.iter().find(|i| i.mesh_slice[3] == index)
                .context("named resident missing from live palette")?;
            assert_eq!(inst.mesh_slice[0], hero.base_vertex);
            assert_eq!(inst.rig_info[1] as usize, crate::HERO_FITTED_JOINTS);
            assert_eq!(inst.rig_info[2], hero.hd_head_layer);
        }
        Ok(())
    }
}
