// SPDX-License-Identifier: Apache-2.0
//! Explicit measured portraits from one immutable v2 cast and v3 fit index.
//! These are inspection models. The caller alone may bind them to residents.
use super::{FaceKey, Installed, Library, group24, hair24::Style, profiles};
use crate::{HERO_FITTED_JOINTS, HERO_MAX_JOINTS, HERO_MAX_SLOTS, LODS, pose_pool::LIVE_POSE_JOINTS};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeSet;
use std::path::Path;

/// The original one-based source slot is independent of a model ID, a
/// texture layer, a live palette slot and any simulation seat or citizen.
#[derive(Debug, Clone)]
pub struct MeasuredPortrait {
    pub slot: usize,
    pub model: u32,
    pub fit_sha256: String,
    pub index_sha256: String,
    pub head_sha256: String,
    pub body_sha256: String,
    pub expression_sha256: String,
    pub body_dna_sha256: String,
    pub generator_sha256: String,
    pub seed: u64,
    pub identity: u64,
    pub is_male: bool,
    pub stature_m: f32,
    pub requested_hair: String,
    pub applied_hair: String,
}

impl Installed {
    /// Only explicit group installs have per-slot inspection metadata.
    pub fn measured_portraits(&self) -> impl Iterator<Item = &MeasuredPortrait> {
        self.measurements.values().filter_map(|m| m.portrait.as_ref())
    }

    pub fn measured_portrait(&self, slot: usize) -> Option<&MeasuredPortrait> {
        self.measured_portraits().find(|p| p.slot == slot)
    }
}

fn check_capacity(lib: &Library, count: usize) -> Result<()> {
    ensure!((2..=8).contains(&count) && count <= HERO_MAX_SLOTS,
        "expected two to eight explicit measured portraits");
    ensure!(lib.meta.metahuman_actor.is_none() && lib.hd_heads.is_empty()
        && lib.meta.model_names.len() == lib.models.len(),
        "expected a fresh generated library");
    ensure!(lib.meshes.len() <= super::super::MAX_MESHES.saturating_sub(count * LODS),
        "insufficient agent mesh slots for {count} portraits");
    ensure!(lib.materials.len() <= usize::from(u16::MAX) + 1 - count * 9,
        "insufficient portrait material slots");
    Ok(())
}

fn selected_cut(slot: usize, requested: &str, styled: bool) -> Result<Option<Style>> {
    if Style::Lob.source() == (slot, requested) {
        return Ok(Some(Style::Lob));
    }
    if !styled {
        return Ok(None);
    }
    [Style::Ponytail, Style::Waves].into_iter()
        .find(|cut| cut.source() == (slot, requested))
        .map(Some)
        .with_context(|| format!("no registered native cut for slot {slot} ({requested})"))
}

impl Library {
    /// Install only the named source slots, in ascending source order. Slot
    /// one, when present, retains the single-portrait priority and lob. Other
    /// unsupported styling requests keep the verified source hair and are
    /// reported through measured_portrait(). The original player and random
    /// people pool are untouched. Consuming the library prevents publication
    /// of a partial group if a later fit, material or pose check fails.
    pub fn with_fitted_group(self, root: &Path, profile: &Path, slots: &[usize]) -> Result<Self> {
        self.install_fitted_group(root, profile, slots, false)
    }

    /// Require the exact authored cut for each selected slot. Only the verified
    /// 24b lob (1), ponytail (3) and waves (5) are available on this path.
    pub fn with_styled_fitted_group(self, root: &Path, profile: &Path, slots: &[usize]) -> Result<Self> {
        self.install_fitted_group(root, profile, slots, true)
    }

    fn install_fitted_group(mut self, root: &Path, profile: &Path, slots: &[usize], styled: bool) -> Result<Self> {
        check_capacity(&self, slots.len())?;
        let mut ordered = slots.to_vec();
        ordered.sort_unstable();
        let selected = group24::select_many(root, profile, &ordered)?;
        let mut all = Installed::new(&selected[0].manifest, self.meta.people_models.len(), true);
        let mut layers = None;
        let mut skeletons = BTreeSet::new();
        let mut names = self.meta.model_names.iter().cloned().collect::<BTreeSet<_>>();
        for (layer, choice) in selected.into_iter().enumerate() {
            let slot = choice.source_index + 1;
            let face = FaceKey::from_provenance(&choice.proof).context("missing portrait identity")?;
            let actor = &choice.cast.actors[0];
            let digest = |file: &str| actor.sha256.get(file).cloned().context("missing portrait digest");
            let head_sha256 = digest("head.eom")?;
            let body_sha256 = digest("body.eom")?;
            let expression_sha256 = digest("expressions.eoa")?;
            let body_dna_sha256 = choice.proof["inputs"]["body"]["sha256"].as_str()
                .filter(|hash| super::valid_sha256(hash)).context("missing body identity")?.to_owned();
            let style = selected_cut(slot, &choice.hair, styled)?;
            let hair = style.map_or("source", |cut| cut.source().1);
            let first_groom = self.strand_grooms.len();
            let first_mesh = self.meshes.len();
            let first_model = self.models.len();
            let first_vertex = self.vertices.len();
            let first_header = self.morph_headers.len();
            self = self.assemble_selected(root, profile, choice, layer, false, style)
                .with_context(|| format!("fitting group slot {slot}"))?;
            let mut part = self.meta.metahuman_actor.take().context("missing group portrait")?;
            let model = part.portrait_model().context("missing fitted model")?;
            let row = part.selected_portrait.take().context("missing selected source row")?;
            let stature_m = part.stature_m.context("missing fitted height")?;
            ensure!(row.slot == slot && part.manifest_sha256 == all.manifest_sha256
                && part.face_keys.as_slice() == [Some(face.clone())]
                && !all.face_keys.contains(&Some(face.clone()))
                && !self.meta.people_models.contains(&model)
                && model as usize == first_model && self.models.len() == first_model + 1
                && self.meshes.len() == first_mesh + LODS
                && names.insert(self.meta.model_names[first_model].clone()),
                "ambiguous group identity or model at slot {slot}");
            profiles::check_layers(&self, layer, first_groom, &mut layers)?;
            let maps = &self.hd_heads[layer];
            let hero = self.meta.hero_models.iter().find(|h| h.model == model)
                .context("missing fitted hero")?;
            let gpu = &self.models[first_model];
            let base = hero.base_vertex as usize;
            let end = base.checked_add(hero.vertex_count as usize).context("invalid hero range")?;
            ensure!(hero.hd_head_layer as usize == layer && hero.default_grooms[0] as usize == first_groom
                && maps.res == 4096 && maps.body_res == 2048
                && !maps.head_albedo_bc3.is_empty() && !maps.body_albedo_bc3.is_empty()
                && hero.has_morphs && base == first_vertex && end <= self.vertices.len()
                && hero.lod0_mesh == gpu.meshes[0] && !part.eye_overlay(hero.lod0_mesh).is_empty()
                && gpu.meshes.iter().enumerate().all(|(i, &mesh)| mesh as usize == first_mesh + i),
                "invalid independent surface or layer for slot {slot}");
            ensure!(gpu.joints as usize == LIVE_POSE_JOINTS && skeletons.insert(gpu.skeleton)
                && part.actor_bind(model).is_some_and(|bind| bind.len() == LIVE_POSE_JOINTS)
                && part.knee_rig(model).is_some()
                && part.actor_lod1_sources(model).is_some_and(|src| !src.is_empty()
                    && src.iter().all(|&i| i < hero.vertex_count)),
                "invalid measured rig for slot {slot}");
            let extras = self.hero_extra.get(base..end).context("missing hero attributes")?;
            ensure!(extras.iter().filter(|e| e.morph_vertex != u32::MAX).all(|e|
                (first_header..self.morph_headers.len()).contains(&(e.morph_vertex as usize))),
                "cross-portrait expression range for slot {slot}");
            if style.is_some() {
                ensure!(extras.iter().any(|v| matches!(v.attrs, [crate::HERO_GROOM_LOCK, _, _, 0x86])),
                    "missing authored {hair} for slot {slot}");
            }
            if layer == 0 {
                all.selected_portrait = Some(row.clone());
                all.fit_sha256 = part.fit_sha256.clone();
                all.stature_m = Some(stature_m);
                all.crown_y = part.crown_y;
            }
            let portrait = MeasuredPortrait {
                slot, model, stature_m, head_sha256, body_sha256, expression_sha256, body_dna_sha256,
                fit_sha256: part.fit_sha256.clone().context("missing fit digest")?,
                index_sha256: row.index_sha256, requested_hair: row.requested_hair,
                applied_hair: hair.to_owned(), is_male: hero.is_male,
                generator_sha256: face.generator, seed: face.seed, identity: face.identity,
            };
            all.measurements.insert(model, profiles::Measurement::take(&mut part, Some(portrait))?);
            all.models.push(model);
            all.names.append(&mut part.names);
            all.knees.append(&mut part.knees);
            all.face_keys.append(&mut part.face_keys);
            all.eye_overlays.append(&mut part.eye_overlays);
        }
        all.validate_knee_vertices(&self)?;
        for row in all.measured_portraits() {
            if row.requested_hair != row.applied_hair {
                eprintln!("MetaHuman group slot {}: requested hair {}, keeping verified source hair",
                    row.slot, row.requested_hair);
            }
        }
        self.meta.metahuman_actor = Some(all);
        Ok(self)
    }
}

// Baked motion stays at the source width. Only the live palette uses the
// eight corrective knee matrices.
const _: () = assert!(LIVE_POSE_JOINTS == 55 && HERO_FITTED_JOINTS == 63
    && HERO_FITTED_JOINTS <= HERO_MAX_JOINTS);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose_pool::{LiveHeroRequest, LivePosePool, live_bind};
    use crate::{GpuAgent, HERO_MORPH_WEIGHTS};
    use glam::{Quat, Vec3};
    use std::path::PathBuf;

    #[test]
    fn measured_group_reserves_the_whole_mesh_budget_before_installing() {
        let mut lib = Library::default();
        for count in [0, 1, 9, usize::MAX] {
            assert!(check_capacity(&lib, count).is_err());
        }
        lib.meshes.resize(super::super::super::MAX_MESHES - 2 * LODS, Default::default());
        assert!(check_capacity(&lib, 2).is_ok());
        assert!(check_capacity(&lib, 3).is_err());
        lib.meshes.push(Default::default());
        assert!(check_capacity(&lib, 2).is_err());
        lib.meshes.clear();
        lib.hd_heads.push(Default::default());
        assert!(check_capacity(&lib, 2).is_err());
    }

    #[test]
    fn measured_group_only_applies_the_registered_lob() {
        assert_eq!(selected_cut(1, "lob", false).unwrap(), Some(Style::Lob));
        assert_eq!(selected_cut(1, "source", false).unwrap(), None);
        assert_eq!(selected_cut(3, "lob", false).unwrap(), None);
        for requested in ["source", "bun", "side-part", "crop", "ponytail", "waves"] {
            assert_eq!(selected_cut(1, requested, false).unwrap(), None);
        }
        for cut in [Style::Ponytail, Style::Waves] {
            let (slot, name) = cut.source();
            assert_eq!(selected_cut(slot, name, false).unwrap(), None);
            assert_eq!(selected_cut(slot, name, true).unwrap(), Some(cut));
            assert!(selected_cut(slot, "source", true).is_err());
            assert!(selected_cut(1, name, true).is_err());
        }
        assert_eq!(selected_cut(1, "lob", true).unwrap(), Some(Style::Lob));
        assert!(selected_cut(3, "waves", true).is_err());
        assert!(selected_cut(5, "ponytail", true).is_err());
        assert!(selected_cut(2, "bun", true).is_err());
    }

    #[test]
    #[ignore = "requires EO_GRP24B, EO_REPO_ROOT and the installed motion packs"]
    fn measured_group_two_verified_portraits_keep_separate_live_slots() -> Result<()> {
        let path = |key: &str| std::env::var_os(key).map(PathBuf::from)
            .with_context(|| format!("supply {key}"));
        let group = path("EO_GRP24B")?;
        let repo = path("EO_REPO_ROOT")?;
        let root = group.join("actor");
        let profile = group.join("fit");
        let lib = Library::cook_generated_sample(&repo)?;
        let pool = lib.meta.people_models.clone();
        let heights = lib.meta.family_heights.clone();
        let player = lib.meta.player_model;
        let original_meshes = lib.meshes.len();
        let original_bones = lib.bones.len();
        // Deliberately reverse the source order. The result must preserve
        // the slot-one primary and must not insert either into the generator.
        let lib = lib.with_fitted_group(&root, &profile, &[3, 1])?;
        let cast = lib.meta.metahuman_actor.as_ref().context("missing measured group")?;
        let a = cast.measured_portrait(1).context("missing slot one")?;
        let b = cast.measured_portrait(3).context("missing slot three")?;
        assert_eq!(cast.models, [a.model, b.model]);
        assert_eq!(cast.portrait_model(), Some(a.model));
        assert_eq!(cast.selected_portrait.as_ref().unwrap().slot, 1);
        assert_eq!(cast.stature_m, Some(a.stature_m));
        assert_eq!(cast.fit_sha256.as_deref(), Some(a.fit_sha256.as_str()));
        assert_eq!(cast.manifest_sha256, "4a0bb489a2e5991f20066a0b5304c58e9c9b895837804e0433b7eef6591f2e16");
        assert_eq!(a.index_sha256, "9eb3bd9f6e0191080e0a903ecb431230d732f3a1c464d5e94c900eaa47d025ec");
        assert_eq!(a.index_sha256, b.index_sha256);
        assert_eq!(a.fit_sha256, "dab7dca1ff798a77291ca358bbf246281d9e95f9c995072f99378aca86db5e9e");
        assert_eq!(b.fit_sha256, "4bb200ecaa123c8f68e1e6870e6d69b0c82db82203d1fa1421f2e788a842ddee");
        assert_eq!((&*a.requested_hair, &*a.applied_hair), ("lob", "lob"));
        assert_eq!((&*b.requested_hair, &*b.applied_hair), ("ponytail", "source"));
        assert!(!a.is_male && !b.is_male);
        assert_eq!(a.body_dna_sha256, b.body_dna_sha256);
        assert_ne!(a.identity, b.identity);
        assert_ne!(a.head_sha256, b.head_sha256);
        assert_ne!(a.expression_sha256, b.expression_sha256);
        assert!(cast.measured_portrait(2).is_none());
        assert_eq!(lib.meta.people_models, pool);
        assert_eq!(lib.meta.family_heights, heights);
        assert_eq!(lib.meta.player_model, player);
        assert_eq!(lib.meshes.len(), original_meshes + 2 * LODS);
        assert_eq!(lib.hd_heads.len(), 2);
        assert_eq!(cast.identity_group(0), Some(0));
        assert_eq!(cast.identity_group(1), Some(1));
        cast.validate_knee_vertices(&lib)?;
        let mut previous_end = original_bones / 3;
        let mut heroes = Vec::new();
        for (layer, p) in [a, b].into_iter().enumerate() {
            let model = lib.models[p.model as usize];
            let hero = lib.meta.hero_models.iter().find(|m| m.model == p.model)
                .context("missing hero")?;
            let base = model.skeleton as usize;
            assert_eq!(base, previous_end);
            previous_end += lib.meta.clip_frames.iter().sum::<u32>() as usize * LIVE_POSE_JOINTS;
            assert_eq!(cast.actor_bind(p.model), live_bind(&lib, p.model));
            assert_eq!(cast.baked_rest(&lib, base).unwrap().bind.as_slice(),
                live_bind(&lib, p.model).unwrap());
            assert!(cast.knee_rig(p.model).is_some());
            assert!(!cast.is_crowd_model(p.model));
            assert_eq!(hero.hd_head_layer as usize, layer);
            assert_eq!(hero.default_grooms[0] as usize, layer);
            assert!(!cast.eye_overlay(hero.lod0_mesh).is_empty());
            let mesh = lib.meshes[hero.lod0_mesh as usize];
            let start = hero.base_vertex as usize;
            let end = start + hero.vertex_count as usize;
            let first = mesh.first_index as usize;
            let indices = &lib.indices[first..first + mesh.index_count as usize];
            assert!(indices.iter().all(|&i| i < hero.vertex_count));
            if layer == 0 {
                // Same vertex and local index stream as the standalone
                // 24b lob receipt, without a second full library cook.
                let mut bytes = bytemuck::cast_slice::<_, u8>(&lib.vertices[start..end]).to_vec();
                bytes.extend_from_slice(bytemuck::cast_slice(indices));
                assert_eq!(super::super::hex_digest(&bytes),
                    "4161741acc4cf74a123be3db1490fd4efb4914dff1c20ad4638919622ef50f9d");
            }
            heroes.push(hero);
        }
        assert_eq!(lib.bones.len(), previous_end * 3);
        let agents = [a, b].map(|p| GpuAgent {
            model: p.model, rot: Quat::IDENTITY.to_array(), scale: 1.,
            clip: crate::CLIP_IDLE, ..Default::default()
        });
        let requests = [1, 0].map(|i| LiveHeroRequest {
            citizen_key: i as u64 + 1, agent_index: i as u32, agent: &agents[i],
            rich: None, region_origin: [0.; 2], dist_to_cam: 2. - i as f32,
            seated_wheel_local: None, seated_steer_rad: 0., ev100: 12., cold_fog: 0.,
            rain_wetness: 0., wind_world: Vec3::ZERO, dna: None, emit_strands: false,
            pose_override: None,
        });
        let (frame, evaluated) = LivePosePool::new(2).evaluate(&lib, &requests, 0., |_, _| 0.);
        assert_eq!(evaluated.len(), 2);
        assert_eq!(frame.instances.len(), 2);
        assert_eq!(frame.live_bones.len(), 2 * HERO_MAX_JOINTS * 3);
        assert_eq!(frame.morph_weights.len(), 2 * HERO_MORPH_WEIGHTS);
        assert!(frame.live_bones.iter().flatten().all(|x| x.is_finite()));
        for (slot, instance) in frame.instances.iter().enumerate() {
            let hero = heroes[instance.mesh_slice[3] as usize];
            assert_eq!(instance.rig_info[..3], [slot as u32, HERO_FITTED_JOINTS as u32, hero.hd_head_layer]);
            assert_eq!(instance.mesh_slice[..2], [hero.base_vertex, hero.vertex_count]);
        }
        assert_eq!(frame.instances[0].mesh_slice[3], 0);
        assert_eq!(frame.instances[1].mesh_slice[3], 1);
        Ok(())
    }
}
