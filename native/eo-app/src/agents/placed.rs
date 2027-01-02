//! Editor people use the same ordered feed as actors in the simulation.
//! A late worker publication cannot move or resurrect an edited placement.
use super::AgentRuntime;
use eo_agents::{
    GpuAgent, HERO_MAX_JOINTS, HERO_MORPH_WEIGHTS, HeroFrameOutput, feed::PlacedPerson,
};
use std::sync::Arc;

#[derive(Default)]
pub(super) struct Placements {
    pub(super) requested: Option<Arc<[PlacedPerson]>>,
    accepted: bool,
}

fn same(a: &[PlacedPerson], b: &[PlacedPerson]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            let mut body = a.body;
            // A playing clip keeps advancing in the live feed. Explicit phase edits
            // including a transition to or from a held pose invalidate the old rows.
            if !a.frozen {
                body.anim = b.body.anim;
                body.clip_phase = b.body.clip_phase;
            }
            a.id == b.id && a.frozen == b.frozen && body == b.body
        })
}

// Only the final rows belong to the editor. Pose slots are sorted by proximity,
// so keep each original palette, expression and groom with its surviving owner.
fn retire(rows: &mut Arc<Vec<GpuAgent>>, hero: &mut Option<Arc<HeroFrameOutput>>, count: usize) {
    let first = rows.len() - count;
    Arc::make_mut(rows).truncate(first);
    let Some(old) = hero else { return };
    if !old
        .instances
        .iter()
        .any(|i| i.mesh_slice[3] as usize >= first)
    {
        return;
    }
    let mut kept = HeroFrameOutput::default();
    for (slot, mut instance) in old.instances.iter().copied().enumerate() {
        if instance.mesh_slice[3] as usize >= first {
            continue;
        }
        let next = kept.instances.len() as u32;
        let bones = HERO_MAX_JOINTS * 3;
        let begin = instance.rig_info[0] as usize * bones;
        kept.live_bones
            .extend_from_slice(&old.live_bones[begin..begin + bones]);
        let start = slot * HERO_MORPH_WEIGHTS;
        kept.morph_weights
            .extend_from_slice(&old.morph_weights[start..start + HERO_MORPH_WEIGHTS]);
        instance.rig_info[0] = next;
        kept.instances.push(instance);
        kept.crowd_dedup_indices.push(instance.mesh_slice[3]);
        for groom in old
            .strand_instances
            .iter()
            .filter(|g| g.hero_slot == slot as u32)
        {
            kept.strand_instances.push(eo_agents::HeroStrandInstance {
                hero_slot: next,
                ..*groom
            });
        }
    }
    *hero = (!kept.instances.is_empty()).then(|| Arc::new(kept));
}

impl Placements {
    pub(super) fn accept(&mut self, incoming: &mut eo_agents::feed::FeedOutput) {
        self.accepted = false;
        if let Some(placed) = &incoming.placed {
            if self.requested.as_ref().is_some_and(|now| same(now, placed)) {
                self.accepted = true;
            } else {
                retire(&mut incoming.agents, &mut incoming.hero, placed.len());
            }
        }
    }

    pub(super) fn restore_rows(&self, source: &[GpuAgent], dest: &mut [GpuAgent]) {
        if self.accepted
            && let Some(placed) = &self.requested
        {
            let start = source.len() - placed.len();
            dest[start..].copy_from_slice(&source[start..]);
        }
    }

    pub(super) fn waiting(&self) -> &[PlacedPerson] {
        if self.accepted {
            &[]
        } else {
            self.requested.as_deref().unwrap_or_default()
        }
    }
}

impl AgentRuntime {
    pub(crate) fn place_people(&mut self, people: Vec<PlacedPerson>) {
        let old = self.placed.requested.as_deref().unwrap_or_default();
        if self.placed.accepted && !same(old, &people) {
            if let Some(last) = &mut self.last {
                retire(last, &mut self.last_hero, old.len());
            }
            self.hero_on_gpu = false;
            self.placed.accepted = false;
        }
        self.placed.requested = (!people.is_empty()).then(|| people.into());
    }

    /// Report an actual renderer claim separately from simply being submitted.
    pub(crate) fn placed_poses(&self, renderer: &eo_render::Renderer) -> serde_json::Value {
        use serde_json::json;
        let Some(people) = &self.placed.requested else {
            return json!({});
        };
        let gpu = renderer
            .agents
            .get()
            .filter(|g| g.enabled() && renderer.planet_scene().is_none());
        let hero = gpu.and_then(|g| g.hero());
        let claimed = hero.map(|h| h.claimed_agent_indices()).unwrap_or_default();
        let draws = hero.map(|h| h.portrait_draws()).unwrap_or_default();
        let mut states = json!({});
        for (offset, person) in people.iter().enumerate() {
            let index = self
                .placed
                .accepted
                .then(|| {
                    self.last
                        .as_ref()
                        .and_then(|rows| rows.len().checked_sub(people.len()))
                        .map(|first| first + offset)
                })
                .flatten();
            let active = index.is_some_and(|i| claimed.contains(&(i as u32)));
            let reason = if gpu.is_none() {
                Some("agents_unavailable")
            } else if !self.opts.npc.live_pose {
                Some("live_pose_disabled")
            } else if self.feed.is_none() {
                Some("no_character_feed")
            } else if hero.is_none() {
                Some("hero_renderer_unavailable")
            } else if !self.placed.accepted {
                Some("waiting_for_pose")
            } else if !active {
                Some("not_selected_or_filtered")
            } else {
                None
            };
            let body = &person.body;
            let draw = draws.as_array().and_then(|rows| {
                rows.iter().find(|d| {
                    active
                        && d["model"] == body.model
                        && d["agent_index"].as_u64() == index.map(|i| i as u64)
                })
            });
            states[&person.id] = json!({
                "state": if active { "live" } else { "ordinary" },
                "reason":reason, "model":body.model, "feed":self.feed_taken, "agent_index":index,
                "position":body.pos, "phase":body.clip_phase, "draw":draw,
                "strand_renderer":hero.is_some_and(|h| h.strands().is_some()),
            });
        }
        states
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn actor() -> PlacedPerson {
        PlacedPerson {
            id: "object.left".into(),
            frozen: true,
            body: GpuAgent {
                model: 5,
                scale: 1.,
                clip: eo_agents::CLIP_WALK,
                ..Default::default()
            },
        }
    }

    #[test]
    fn placed_live_pose_rejects_stale_identity_phase_motion_and_deletion() {
        let mut current = [actor()];
        let original = current.clone();
        assert!(same(&current, &original));
        current[0].id = "object.right".into();
        assert!(!same(&current, &original));
        current = original.clone();
        current[0].body.pos[0] = 1.;
        assert!(!same(&current, &original));
        current = original.clone();
        current[0].body.clip_phase = 0.2;
        current[0].body.anim = 0.2;
        assert!(!same(&current, &original));
        current[0].frozen = false;
        assert!(!same(&current, &original));
        let mut playing = original;
        playing[0].frozen = false;
        assert!(same(&current, &playing));
        assert!(!same(&current, &[]));
    }

    #[test]
    fn placed_live_pose_owns_the_staged_row_only_after_the_matching_feed() {
        let mut placements = Placements {
            requested: Some(Arc::from([actor()])),
            accepted: false,
        };
        assert_eq!(placements.waiting().len(), 1);
        let rows = [GpuAgent::default(), actor().body];
        let mut interpolated = [GpuAgent {
            scale: 2.,
            ..Default::default()
        }; 2];
        placements.restore_rows(&rows, &mut interpolated);
        assert_eq!(interpolated[1].scale, 2.);
        placements.accepted = true;
        assert!(placements.waiting().is_empty());
        placements.restore_rows(&rows, &mut interpolated);
        assert_eq!(interpolated[0].scale, 2.);
        assert_eq!(interpolated[1], actor().body);
    }

    #[test]
    fn placed_live_pose_retires_only_its_own_rows_bones_morphs_and_groom() {
        let mut bodies = Arc::new(vec![GpuAgent::default(), actor().body]);
        let mut frame = HeroFrameOutput::default();
        for (slot, owner) in [(0, 1), (1, 0)] {
            let mut instance = eo_agents::HeroInstanceData::default();
            instance.rig_info[0] = slot;
            instance.mesh_slice[3] = owner;
            frame.instances.push(instance);
            frame.crowd_dedup_indices.push(owner);
            frame
                .live_bones
                .extend(vec![[slot as f32; 4]; HERO_MAX_JOINTS * 3]);
            frame
                .morph_weights
                .extend(vec![slot as f32; HERO_MORPH_WEIGHTS]);
            frame.strand_instances.push(eo_agents::HeroStrandInstance {
                hero_slot: slot,
                groom_id: slot,
                ..Default::default()
            });
        }
        let mut hero = Some(Arc::new(frame));
        retire(&mut bodies, &mut hero, 1);
        assert_eq!(bodies.as_slice(), &[GpuAgent::default()]);
        let h = hero.unwrap();
        assert_eq!(h.instances.len(), 1);
        assert_eq!(h.instances[0].rig_info[0], 0);
        assert_eq!(h.instances[0].mesh_slice[3], 0);
        assert_eq!(h.crowd_dedup_indices, [0]);
        assert_eq!(h.live_bones, vec![[1.; 4]; HERO_MAX_JOINTS * 3]);
        assert_eq!(h.morph_weights, vec![1.; HERO_MORPH_WEIGHTS]);
        assert_eq!(h.strand_instances.len(), 1);
        assert_eq!(
            (
                h.strand_instances[0].hero_slot,
                h.strand_instances[0].groom_id
            ),
            (0, 1)
        );
    }
}
