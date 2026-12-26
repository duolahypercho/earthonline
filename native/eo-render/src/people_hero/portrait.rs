//! Hysteresis for the optional live portrait mesh. A narrow lens can need
//! the close geometry even when the actor is several metres from the eye.

use super::{
    HERO_MAX_INSTANCES, HERO_MAX_JOINTS, HERO_MORPH_WEIGHTS, HeroFrameUpload, HeroInstanceData, MeshSplit,
    Vec3,
};
use crate::agents::{GENERATED_HEAD_M, GENERATED_NEAR_HEAD_FRACTION, generated_closeup_near};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct View {
    pub eye: Vec3,
    pub focal_heights: f32,
    pub reduced: u64,
    // A held frame still needs a new instance upload after a material edit.
    pub lip_tint: u8,
    pub uploaded_lip_tint: u8,
    // The raw pose order can change when the closest walkers trade places.
    // Retain the matching agent and source mesh for held frames and hysteresis.
    generated: Vec<Option<(u32, u32)>>,
}

/// Match the live palette and the expression tags used by the lower tier.
/// Only use the validated source and destination pair from this model.
pub(super) fn link_generated_tiers(
    lib: &eo_agents::library::Library,
    model: u32,
    splits: &mut HashMap<u32, MeshSplit>,
) {
    let Some(near_id) = generated_closeup_near(lib, model) else {
        return;
    };
    let full = lib.meshes[lib.models[model as usize].meshes[0] as usize];
    let near = lib.meshes[near_id as usize];
    let (base, next) = (full.base_vertex as u32, near.base_vertex as u32);
    let (Some(&source), Some(&target)) = (splits.get(&base), splits.get(&next)) else {
        return;
    };
    if source.model != model
        || target.model != model
        || source.lod != 0
        || target.lod != 1
        || source.portrait
        || target.portrait
        || source.lid_fit[1] <= 0.
        || target.vert_count >= source.vert_count
        || target.skin_count == 0
        || target.baked_skel != source.baked_skel
        || target.baked_joints != source.baked_joints
        || target.base_vertex as usize + target.vert_count as usize > lib.vertices.len()
    {
        return;
    }
    // The lower tier has separate sclera, lids and iris, plus a jaw-skinned
    // lower lip. A mesh missing any of these cannot reproduce the live pose.
    let mut parts = 0u32;
    let indices = &lib.indices[near.first_index as usize..(near.first_index + near.index_count) as usize];
    for &index in indices {
        let part = (lib.vertices[next as usize + index as usize].tag >> 16) & 255;
        if (1..=4).contains(&part) {
            parts |= 1 << part;
        }
    }
    if parts != 0b1_1110 {
        return;
    }
    splits.get_mut(&base).unwrap().generated_near = Some(next);
    splits.get_mut(&next).unwrap().generated_source = Some(base);
}

pub(super) fn near_split(splits: &HashMap<u32, MeshSplit>, source: MeshSplit) -> Option<MeshSplit> {
    let mut near = *splits.get(&source.near_base.or(source.generated_near)?)?;
    if source.generated_near.is_some() {
        if near.generated_source != Some(source.base_vertex) {
            return None;
        }
        // Both tiers share the orbital fit and the refitted head origin.
        // Only fitted portraits carry HERO_JOB_REDUCED and strand controls.
        near.lid_fit = source.lid_fit;
        near.head_origin = source.head_origin;
    }
    Some(near)
}

fn generated_walker(
    source: &MeshSplit,
    inst: &HeroInstanceData,
    crowd: &[eo_agents::GpuAgent],
    frame: HeroFrameUpload<'_>,
    slot: usize,
) -> Option<(u32, u32)> {
    let agent = inst.mesh_slice[3];
    let walker = crowd.get(agent as usize)?;
    let pose = inst.rig_info[0] as usize;
    let joints = eo_agents::pose_pool::LIVE_POSE_JOINTS;
    if agent >= crate::agents::AGENT_CAPACITY
        || walker.flags & eo_agents::AGENT_PLAYER != 0
        || walker.model != source.model
        || walker.pos != inst.pos_scale[..3]
        || walker.scale.max(0.5) != inst.pos_scale[3]
        || !walker.scale.is_finite()
        || walker.scale <= 0.
        || inst.mesh_slice[1] != source.vert_count
        || pose >= HERO_MAX_INSTANCES
        || inst.rig_info[1] as usize != joints
        || frame.live_bones.len() < (pose * HERO_MAX_JOINTS + joints) * 3
        || frame.morph_weights.len() < (slot + 1) * HERO_MORPH_WEIGHTS
        || inst.rig_info[3] & (eo_agents::HERO_FLAG_HUMAN_DNA | eo_agents::HERO_FLAG_HERO_CAST) != 0
        || frame
            .strand_instances
            .iter()
            .any(|strand| strand.hero_slot as usize == slot)
    {
        return None;
    }
    Some((source.base_vertex, agent))
}

impl View {
    fn reduce(&self, bit: u64, scale: f32, head: Vec3) -> bool {
        // Enter the smaller mesh below a quarter of frame height. Require
        // another 3% of frame height to change back on a slow camera dolly.
        let threshold = if self.reduced & bit != 0 { 0.28 } else { 0.25 };
        self.focal_heights > 0. && 0.24 * scale * self.focal_heights < threshold * head.distance(self.eye)
    }

    pub fn update(
        &mut self,
        splits: &HashMap<u32, MeshSplit>,
        frame: HeroFrameUpload<'_>,
        crowd: &[eo_agents::GpuAgent],
        shown: u64,
    ) {
        self.uploaded_lip_tint = self.lip_tint;
        let previous = self.reduced;
        let mut current = [None; HERO_MAX_INSTANCES];
        let mut used = 0;
        for (i, inst) in frame.instances.iter().take(HERO_MAX_INSTANCES).enumerate() {
            let bit = 1u64 << i;
            let Some(source) = splits.get(&inst.mesh_slice[0]) else {
                continue;
            };
            if shown & bit == 0 || source.generated_near.is_none() {
                continue;
            }
            let Some(key) = generated_walker(source, inst, crowd, frame, i) else {
                continue;
            };
            // Fitted actors retain their existing slot-based hysteresis.
            let held = self
                .generated
                .iter()
                .enumerate()
                .any(|(j, old)| *old == Some(key) && previous & (1 << j) != 0);
            if held {
                self.reduced |= bit;
            } else {
                self.reduced &= !bit;
            }
            used = i + 1;
            current[i] = Some(key);
        }
        self.generated.clear();
        self.generated.extend_from_slice(&current[..used]);
        self.reduced = self.choose(splits, frame.instances, shown);
    }

    pub fn choose(
        &self,
        splits: &HashMap<u32, MeshSplit>,
        instances: &[HeroInstanceData],
        shown: u64,
    ) -> u64 {
        let mut reduced = 0;
        for (i, inst) in instances.iter().take(HERO_MAX_INSTANCES).enumerate() {
            let bit = 1u64 << i;
            let Some(source) = splits.get(&inst.mesh_slice[0]) else {
                continue;
            };
            if shown & bit == 0
                || inst.rig_info[3] & (eo_agents::HERO_FLAG_STRUCK | eo_agents::HERO_FLAG_SEATED) != 0
            {
                continue;
            }
            let scale = inst.pos_scale[3].max(0.25);
            let head = Vec3::from_slice(&inst.pos_scale) + Vec3::Y * (1.6 * scale);
            let generated = source.generated_near.is_some()
                && self.generated.get(i) == Some(&Some((source.base_vertex, inst.mesh_slice[3])));
            let reduce = if generated {
                // Keep the same 12% hysteresis as the fitted actor. Protect
                // the eyes through a conversation, including on a long lens.
                let threshold =
                    GENERATED_NEAR_HEAD_FRACTION * if self.reduced & bit == 0 { 1. } else { 1.12 };
                self.focal_heights > 0.
                    && GENERATED_HEAD_M * scale * self.focal_heights < threshold * head.distance(self.eye)
            } else {
                source.near_base.is_some() && self.reduce(bit, scale, head)
            };
            if reduce {
                reduced |= bit;
            }
        }
        reduced
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generated_pair() -> HashMap<u32, MeshSplit> {
        let full = MeshSplit {
            base_vertex: 100,
            vert_count: 90,
            model: 3,
            generated_near: Some(200),
            lid_fit: [0.034, 0.015, 0.024, 1.],
            head_origin: [0.01, 1.61, 0.03, 0.22],
            ..Default::default()
        };
        let near = MeshSplit {
            base_vertex: 200,
            vert_count: 40,
            model: 3,
            lod: 1,
            generated_source: Some(100),
            ..Default::default()
        };
        HashMap::from([(100, full), (200, near)])
    }

    #[test]
    fn generated_live_tiers_require_an_ordinary_closeup_with_complete_eye_tags() {
        use eo_agents::{AgentMaterial, AgentVertex, GpuMesh, GpuModel};
        let mut lib = eo_agents::library::Library::default();
        lib.generator = Some(eo_agents::wardrobe::Generator::new(42));
        lib.meta.people_source = "original".into();
        lib.meta.people_models = vec![0];
        lib.materials.push(AgentMaterial {
            base: [0.034, 0.015, 0.024, 1.],
            params: [1., 0., 0., 1.],
            flags: eo_agents::M_ATLAS,
            ..Default::default()
        });
        lib.models.push(GpuModel {
            class: eo_agents::CLASS_PERSON,
            meshes: [0, 1, eo_agents::NO_MESH, eo_agents::NO_MESH],
            joints: 55,
            ..Default::default()
        });
        for parts in [&[7, 8, 15, 6, 0][..], &[1, 2, 3, 4][..]] {
            let mut mesh = GpuMesh {
                base_vertex: lib.vertices.len() as i32,
                first_index: lib.indices.len() as u32,
                pad: [0, 55, 0],
                ..Default::default()
            };
            for (i, &part) in parts.iter().enumerate() {
                let tag = eo_agents::tag_with_role(0, part, eo_agents::M_ROLE_FACE_SKIN);
                lib.vertices.extend(
                    [AgentVertex {
                        tag,
                        ..Default::default()
                    }; 3],
                );
                lib.indices
                    .extend([3 * i as u32, 3 * i as u32 + 1, 3 * i as u32 + 2]);
                mesh.index_count += 3;
            }
            lib.meshes.push(mesh);
        }
        let linked = |lib: &eo_agents::library::Library, on: bool| {
            let features = super::super::HeroPeopleFeatures {
                people_portrait: on,
                ..super::super::HeroPeopleFeatures::ALL
            };
            super::super::build_mesh_splits(lib, &[], features).1[&0].generated_near
        };
        assert_eq!(linked(&lib, true), Some(15));
        assert_eq!(linked(&lib, false), None);
        lib.vertices[0].uv = [49153; 2];
        assert_eq!(linked(&lib, true), None);
        lib.vertices[0].uv = [0; 2];
        lib.vertices[15..18].iter_mut().for_each(|v| v.tag = 0);
        assert_eq!(linked(&lib, true), None);
    }

    #[test]
    fn generated_live_projection_preserves_player_eyes_and_pose_identity() {
        let splits = generated_pair();
        let mut view = View {
            eye: Vec3::Y * 1.6,
            focal_heights: 1.,
            ..Default::default()
        };
        let mut crowd = [eo_agents::GpuAgent {
            model: 3,
            scale: 1.,
            pos: [0., 0., 7.],
            ..Default::default()
        }; 2];
        let mut instances = [HeroInstanceData {
            pos_scale: [0., 0., 7., 1.],
            mesh_slice: [100, 90, 0, 0],
            rig_info: [0, eo_agents::pose_pool::LIVE_POSE_JOINTS as u32, u32::MAX, 0],
            ..Default::default()
        }; 2];
        instances[1].mesh_slice[3] = 1;
        instances[1].rig_info[0] = 1;
        let weights = [0.; HERO_MORPH_WEIGHTS * 2];
        let bones = [[0.; 4]; HERO_MAX_JOINTS * 3 * 2];
        let select = |view: &mut View, instances: &[HeroInstanceData], crowd: &[eo_agents::GpuAgent]| {
            view.update(
                &splits,
                HeroFrameUpload {
                    instances,
                    live_bones: &bones,
                    morph_weights: &weights,
                    ..Default::default()
                },
                crowd,
                3,
            );
            view.reduced
        };
        crowd[1].flags = eo_agents::AGENT_PLAYER;
        assert_eq!(select(&mut view, &instances, &crowd), 1);
        let near = near_split(&splits, splits[&100]).unwrap();
        assert_eq!((near.base_vertex, near.vert_count, near.lod), (200, 40, 1));
        assert_eq!(near.lid_fit, splits[&100].lid_fit);
        assert_eq!(near.head_origin, splits[&100].head_origin);
        assert!(!near.portrait && !near.reduced);
        crowd[1].flags = 0;
        let threshold = GENERATED_HEAD_M / GENERATED_NEAR_HEAD_FRACTION;
        for walker in &mut crowd {
            walker.pos[2] = threshold * 0.94;
        }
        for inst in &mut instances {
            inst.pos_scale[2] = threshold * 0.94;
        }
        instances.swap(0, 1);
        assert_eq!(select(&mut view, &instances, &crowd), 2);
        view.focal_heights = 2.;
        assert_eq!(view.choose(&splits, &instances, 3), 0);
        view.focal_heights = 0.;
        assert_eq!(view.choose(&splits, &instances, 3), 0);
        view.focal_heights = 1.;
        assert_eq!(view.choose(&splits, &instances, 1), 0);
        for flag in [eo_agents::HERO_FLAG_STRUCK, eo_agents::HERO_FLAG_SEATED] {
            instances[1].rig_info[3] = flag;
            assert_eq!(view.choose(&splits, &instances, 3), 0);
        }
        instances[1].rig_info[3] = 0;
        assert_eq!(select(&mut view, &instances, &[]), 0);
        instances[1].mesh_slice[1] = 89;
        assert_eq!(select(&mut view, &instances, &crowd), 0);
        assert!(near_split(&HashMap::new(), splits[&100]).is_none());
    }

    #[test]
    fn generated_live_velocity_uses_the_previous_palette_across_tiers() {
        let splits = generated_pair();
        let source = |base| splits.get(&base).and_then(|s| s.generated_source).unwrap_or(base);
        let before = HeroInstanceData {
            mesh_slice: [100, 90, 0, 9],
            rig_info: [5, 55, u32::MAX, 0],
            ..Default::default()
        };
        let mut after = HeroInstanceData {
            mesh_slice: [200, 40, 20, 9],
            ..before
        };
        let previous = super::super::match_hero_prev_instances_by_base(&[after], &[before], 0., None, source);
        assert_eq!(previous[0].prev_rig, [5, 0, 0, 1]);
        after.mesh_slice[3] = 10;
        let previous = super::super::match_hero_prev_instances_by_base(&[after], &[before], 0., None, source);
        assert_eq!(previous[0].prev_rig[3], 0);
    }

    #[test]
    fn portrait_projection_holds_between_thresholds_and_respects_the_lens() {
        let mut view = View::default();
        assert!(!view.reduce(1, 1., Vec3::Z * 4.), "no selection camera yet");
        view.focal_heights = 1.;
        assert!(!view.reduce(1, 1., Vec3::Z * 0.9));
        assert!(view.reduce(1, 1., Vec3::Z * 1.2));
        view.reduced = 1;
        assert!(view.reduce(1, 1., Vec3::Z * 0.9));
        assert!(!view.reduce(1, 1., Vec3::Z * 0.8));
        view.focal_heights = 3.;
        assert!(!view.reduce(1, 1., Vec3::Z * 1.2));
    }

    #[test]
    fn portrait_sweating_is_independent_of_impact_and_nearby_walkers() {
        use super::super::{HERO_IFLAG_SWEAT_MASK, HERO_IFLAG_SWEAT_SHIFT, pack_hero_realism};
        let view = View {
            eye: Vec3::Y * 2.6,
            focal_heights: 1.,
            ..Default::default()
        };
        let splits = HashMap::from([(
            0,
            MeshSplit {
                near_base: Some(5),
                ..Default::default()
            },
        )]);
        let near = HeroInstanceData {
            pos_scale: [0., 1., 0.3, 1.],
            ..Default::default()
        };
        for hit in [false, true] {
            for q in 0u32..=15 {
                let mut far = HeroInstanceData {
                    pos_scale: [0., 1., 3., 1.],
                    ..Default::default()
                };
                let iris = eo_agents::HERO_EYE_COLOR_MASK;
                far.rig_info[3] = iris | if hit { eo_agents::HERO_FLAG_STRUCK } else { 0 };
                pack_hero_realism(&mut far, q as f32 / 15., q % 2 == 1, Some(0.5));
                let flags = far.rig_info[3];
                assert_eq!(flags & iris, iris);
                assert_eq!((flags & HERO_IFLAG_SWEAT_MASK) >> HERO_IFLAG_SWEAT_SHIFT, q);
                assert_eq!(view.choose(&splits, &[near, far], 3), if hit { 0 } else { 2 });
                assert_eq!(view.choose(&splits, &[far, near], 3), if hit { 0 } else { 1 });
            }
        }
    }

    #[test]
    fn portrait_view_ignores_hidden_or_seated_actors_and_ordinary_meshes() {
        let view = View {
            focal_heights: 1.,
            ..View::default()
        };
        let mut inst = HeroInstanceData {
            pos_scale: [0., 0., 3., 1.],
            ..Default::default()
        };
        let splits = HashMap::from([(
            0,
            MeshSplit {
                near_base: Some(5),
                ..Default::default()
            },
        )]);
        assert_eq!(view.choose(&splits, &[inst], 1), 1);
        assert_eq!(view.choose(&splits, &[inst], 0), 0);
        assert_eq!(view.choose(&HashMap::new(), &[inst], 1), 0);
        inst.rig_info[3] = eo_agents::HERO_FLAG_SEATED;
        assert_eq!(view.choose(&splits, &[inst], 1), 0);
    }
}
