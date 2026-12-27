//! Hysteresis for the optional live portrait mesh. A narrow lens can need
//! the close geometry even when the actor is several metres from the eye.

use super::{
    HERO_MAX_INSTANCES, HeroFrameUpload, HeroInstanceData, MeshSplit, Vec3,
};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct View {
    pub eye: Vec3,
    pub focal_heights: f32,
    pub reduced: u64,
    // A held frame still needs a new instance upload after a material edit.
    pub lip_tint: u8,
    pub uploaded_lip_tint: u8,
}

pub(super) fn near_split(splits: &HashMap<u32, MeshSplit>, source: MeshSplit) -> Option<MeshSplit> {
    splits.get(&source.near_base?).copied()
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
        shown: u64,
    ) {
        self.uploaded_lip_tint = self.lip_tint;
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
            if source.near_base.is_some() && self.reduce(bit, scale, head) {
                reduced |= bit;
            }
        }
        reduced
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_projection_uses_the_registered_mesh_and_its_own_head_origin() {
        let source = MeshSplit {
            base_vertex: 100, near_base: Some(200), portrait: true,
            head_origin: [0., 1.6, 0., 0.22], ..Default::default()
        };
        let near = MeshSplit {
            base_vertex: 200, portrait: true, reduced: true,
            head_origin: [0., 1.61, 0., 0.22], ..Default::default()
        };
        let splits = HashMap::from([(100, source), (200, near)]);
        let mut view = View { focal_heights: 1., ..Default::default() };
        let mut inst = HeroInstanceData {
            pos_scale: [0., 0., -5., 1.], mesh_slice: [100, 90, 0, 9], ..Default::default()
        };
        assert_eq!(view.choose(&splits, &[inst], 1), 1);
        assert_eq!(view.choose(&splits, &[inst], 0), 0);
        view.focal_heights = 10.;
        assert_eq!(view.choose(&splits, &[inst], 1), 0);
        assert_eq!(near_split(&splits, source).unwrap().head_origin, near.head_origin);
        assert!(near_split(&HashMap::new(), source).is_none());

        inst.mesh_slice[0] = 200;
        assert_eq!(view.choose(&splits, &[inst], 1), 0);
        inst.mesh_slice[0] = 100;
        inst.rig_info[3] = eo_agents::HERO_FLAG_SEATED;
        view.focal_heights = 1.;
        assert_eq!(view.choose(&splits, &[inst], 1), 0);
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
