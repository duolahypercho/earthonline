//! Hysteresis for the optional live portrait mesh. A narrow lens can need
//! the close geometry even when the actor is several metres from the eye.

use super::{HeroInstanceData, MeshSplit, Vec3};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct View {
    pub eye: Vec3,
    pub focal_heights: f32,
    pub reduced: bool,
}

impl View {
    fn reduce(&self, scale: f32, head: Vec3) -> bool {
        // Enter the smaller mesh below a quarter of frame height. Require
        // another 3% of frame height to change back on a slow camera dolly.
        let threshold = if self.reduced { 0.28 } else { 0.25 };
        self.focal_heights > 0.
            && 0.24 * scale * self.focal_heights < threshold * head.distance(self.eye)
    }

    pub fn choose(
        &self,
        splits: &HashMap<u32, MeshSplit>,
        instances: &[HeroInstanceData],
        shown: u64,
    ) -> bool {
        instances.iter().take(64).enumerate().any(|(i, inst)| {
            if shown & (1 << i) == 0
                || !splits
                    .get(&inst.mesh_slice[0])
                    .is_some_and(|s| s.near_base.is_some())
                || inst.rig_info[3] & (eo_agents::HERO_FLAG_STRUCK | eo_agents::HERO_FLAG_SEATED)
                    != 0
            {
                return false;
            }
            let scale = inst.pos_scale[3].max(0.25);
            let head = Vec3::from_slice(&inst.pos_scale) + Vec3::Y * (1.6 * scale);
            self.reduce(scale, head)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_projection_holds_between_thresholds_and_respects_the_lens() {
        let mut view = View::default();
        assert!(!view.reduce(1., Vec3::Z * 4.), "no selection camera yet");
        view.focal_heights = 1.;
        assert!(!view.reduce(1., Vec3::Z * 0.9));
        assert!(view.reduce(1., Vec3::Z * 1.2));
        view.reduced = true;
        assert!(view.reduce(1., Vec3::Z * 0.9));
        assert!(!view.reduce(1., Vec3::Z * 0.8));
        view.focal_heights = 3.;
        assert!(!view.reduce(1., Vec3::Z * 1.2));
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
        assert!(view.choose(&splits, &[inst], 1));
        assert!(!view.choose(&splits, &[inst], 0));
        assert!(!view.choose(&HashMap::new(), &[inst], 1));
        inst.rig_info[3] = eo_agents::HERO_FLAG_SEATED;
        assert!(!view.choose(&splits, &[inst], 1));
    }
}
