//! A fixed path-traced still can include actors posed from the same held
//! upload for every draw. A scheduled BLAS refit is then a new submission,
//! but the vertices, materials and placement may be exactly the same.
//! Compare the inputs of the submitted work. Never skip a dispatch, freeze
//! an actor or alter the generation that other history consumers observe.
use super::{DynPlaced, RtPropInstance, RtScene, RtWaterParams, SceneState};
use crate::rt_match::SkinPick;
use std::sync::{Arc, Mutex, Weak};

type Generation = (u64, u64, u64);

pub(super) fn raw(st: &SceneState) -> Generation {
    let builds = st.stats.tlas_builds;
    (
        st.lumen_ownership.unwrap_or(builds),
        builds,
        if st.stats.skin_people == 0 {
            0
        } else {
            st.frame_seq
        },
    )
}

/// All non-portrait skin jobs read the same immutable bound meshes and
/// clip layout. The two mutable inputs are the actor rows and bone atlas.
/// An upload (even one with identical bytes) revokes every outstanding
/// sample. A reader cannot obtain a fresh sample halfway through a write.
#[derive(Default)]
pub(crate) struct PoseInputs(Mutex<Option<Arc<()>>>);

impl PoseInputs {
    pub(crate) fn changing(&self) -> impl Drop + '_ {
        let mut lock = self.0.lock().unwrap();
        *lock = None;
        lock
    }

    fn sample(&self) -> Weak<()> {
        let mut lock = self.0.lock().unwrap();
        Arc::downgrade(lock.get_or_insert_with(|| Arc::new(())))
    }
}

/// The shot owns the sole strong handle. Returning early, including on
/// a capture error, ends the scope without borrowing or mutating a renderer.
#[must_use]
pub struct FixedReferenceScene {
    _held: Arc<()>,
}

impl RtScene {
    pub(crate) fn fixed_reference_scene(&self) -> FixedReferenceScene {
        let (sequence, guard) = Sequence::begin();
        self.state.lock().unwrap().fixed_reference = Some(Box::new(sequence));
        guard
    }

    pub(crate) fn path_generation(&self) -> Generation {
        let st = self.state.lock().unwrap();
        let current = raw(&st);
        st.fixed_reference
            .as_ref()
            .map_or(current, |s| s.generation(current))
    }
}

#[derive(PartialEq)]
struct Geometry {
    skin: Vec<SkinPick>,
    placed: Vec<DynPlaced>,
    // The twin slot also determines which owner's card bit is set.
    twins: Vec<(u32, usize, Option<usize>, RtPropInstance)>,
    ownership: Option<u64>,
    environment: RtWaterParams,
    interior: super::RtInteriorParams,
}

struct Published {
    raw: Generation,
    history: Generation,
    pose: Weak<()>,
    geometry: Geometry,
}

pub(super) struct Sequence {
    shot: Weak<()>,
    offered: Option<Weak<()>>,
    previous: Option<Published>,
}

impl Sequence {
    fn begin() -> (Self, FixedReferenceScene) {
        let guard = FixedReferenceScene {
            _held: Arc::new(()),
        };
        (
            Self {
                shot: Arc::downgrade(&guard._held),
                offered: None,
                previous: None,
            },
            guard,
        )
    }

    pub(super) fn active(&self) -> bool {
        self.shot.strong_count() != 0
    }

    pub(super) fn invalidate(&mut self) {
        self.offered = None;
        self.previous = None;
    }

    pub(super) fn offer(&mut self, pose: Option<&PoseInputs>) {
        self.offered = pose.filter(|_| self.active()).map(PoseInputs::sample);
    }

    pub(super) fn publish(
        &mut self,
        st: &SceneState,
        placed: &[DynPlaced],
        twins: &[(u32, usize, Option<usize>)],
        eligible: bool,
        unchanged: bool,
    ) {
        if !eligible {
            return self.invalidate();
        }
        // The counters now include this submission. skin_people is written
        // below the call site, but eligibility already requires a posed job.
        let builds = st.stats.tlas_builds;
        let submitted = (st.lumen_ownership.unwrap_or(builds), builds, st.frame_seq);
        self.record(
            submitted,
            unchanged,
            Geometry {
                skin: st.skin_active.clone(),
                placed: placed.to_vec(),
                twins: twins
                    .iter()
                    .map(|&(id, i, at)| (id, i, at, st.props[i]))
                    .collect(),
                ownership: st.lumen_ownership,
                environment: st.water_params,
                interior: st.interior_params,
            },
        );
    }

    fn record(&mut self, submitted: Generation, unchanged: bool, geometry: Geometry) {
        let Some(pose) = self.offered.take().filter(|p| p.strong_count() != 0) else {
            return self.invalidate();
        };
        let history = self
            .previous
            .as_ref()
            .filter(|p| {
                unchanged
                    && p.raw.1.checked_add(1) == Some(submitted.1)
                    && p.raw.2.checked_add(1) == Some(submitted.2)
                    && p.pose.ptr_eq(&pose)
                    && p.geometry == geometry
            })
            .map_or(submitted, |p| p.history);
        self.previous = Some(Published {
            raw: submitted,
            history,
            pose,
            geometry,
        });
    }

    fn generation(&self, current: Generation) -> Generation {
        self.previous
            .as_ref()
            .filter(|p| self.active() && p.raw == current && p.pose.strong_count() != 0)
            .map_or(current, |p| p.history)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt_match::{self, SkinCand, SkinKey, SkinLayout, SkinSources};

    fn geometry() -> Geometry {
        let mut sources = SkinSources::default();
        sources.keys.insert(
            (0, 0),
            SkinKey {
                src_first: 7,
                vcount: 3,
                first_index: 12,
                index_count: 3,
                index_shift: 0,
                col_off: 5,
            },
        );
        sources.radius.push(1.);
        sources.creature.push(false);
        let c = SkinCand {
            card_actor: None,
            player_center: None,
            agent: 14,
            model: 0,
            pos: [2., 0., 0.],
            scale: 1.,
            color_flags: [1.; 4],
        };
        let layout = SkinLayout {
            hero_slots: 1,
            hero_v: 3,
            hero_i: 3,
            ..Default::default()
        };
        let skin = rt_match::select(
            glam::Vec3::ZERO,
            &[c],
            &sources,
            &layout,
            [6., 34., 145., 240.],
            [1.5, 6., 20., 60.],
        );
        assert_eq!(skin.len(), 1);
        let p = RtPropInstance {
            orientation: Default::default(),
            pos: [2., 0., 3.],
            yaw: 0.,
            scale: [1.; 3],
            model: 3,
            variant: 0,
            color: [1.; 3],
        };
        Geometry {
            skin,
            placed: vec![DynPlaced {
                card_actor: None,
                dent_requested: false,
                model_key: (1, 3),
                transform: super::super::prop_transform_3x4(p.pos, p.yaw, p.scale),
                color_flags: [1.; 4],
                extra_flags: 0,
                pos: p.pos,
                scale_max: 1.,
            }],
            twins: vec![(2, 0, Some(0), p)],
            ownership: None,
            environment: Default::default(),
            interior: Default::default(),
        }
    }

    fn draw(
        seq: &mut Sequence,
        pose: &PoseInputs,
        raw: Generation,
        geometry: Geometry,
    ) -> Generation {
        seq.offer(Some(pose));
        seq.record(raw, true, geometry);
        seq.generation(raw)
    }

    #[test]
    fn lumen_card_actor_skin_handoff_invalidates_the_throttled_skip_set() {
        use super::super::skin_owners_changed;
        use crate::agents::CardActor::Walker;
        let mut prev = geometry().skin;
        prev[0].card_actor = Some(Walker(1));
        let mut next = prev.clone();
        next[0].pos[2] += 0.1;
        assert!(!skin_owners_changed(&prev, &next));
        next[0].card_actor = Some(Walker(2));
        assert!(skin_owners_changed(&prev, &next));
        next[0].card_actor = None;
        assert!(skin_owners_changed(&prev, &next));
    }

    #[test]
    fn path_reference_fixed_pose_preserves_only_the_held_run() {
        let (mut seq, guard) = Sequence::begin();
        let pose = PoseInputs::default();
        for frame in 1..=1024 {
            assert_eq!(
                draw(&mut seq, &pose, (frame + 87, frame + 87, frame), geometry()),
                (88, 88, 1)
            );
        }
        drop(guard);
        assert_eq!(seq.generation((1111, 1111, 1024)), (1111, 1111, 1024));
    }

    #[test]
    fn path_reference_fixed_pose_rejects_changed_jobs_and_placements() {
        let pose = PoseInputs::default();
        let changes: &[fn(&mut Geometry)] = &[
            |g| g.skin[0].agent += 1,
            |g| g.skin[0].card_actor = Some(crate::agents::CardActor::Walker(14)),
            |g| g.placed[0].card_actor = Some(crate::agents::CardActor::Vehicle(3)),
            |g| g.skin[0].slot += 1,
            |g| g.skin[0].key.first_index += 3,
            |g| g.skin[0].lod += 1,
            |g| g.skin[0].pos[2] += f32::EPSILON,
            |g| g.placed[0].transform[0] += f32::EPSILON,
            |g| g.placed[0].extra_flags += 1,
            |g| g.twins[0].3.yaw += 0.01,
            |g| g.twins[0].2 = None,
            |g| g.environment.sea[2] += 1.,
            |g| g.interior.light_scale[2] += 1.,
            |g| g.ownership = Some(1),
        ];
        for change in changes {
            let (mut seq, _guard) = Sequence::begin();
            draw(&mut seq, &pose, (1, 1, 1), geometry());
            let mut next = geometry();
            change(&mut next);
            assert_eq!(draw(&mut seq, &pose, (2, 2, 2), next), (2, 2, 2));
            assert_eq!(draw(&mut seq, &pose, (3, 3, 3), geometry()), (3, 3, 3));
            assert_eq!(draw(&mut seq, &pose, (4, 4, 4), geometry()), (3, 3, 3));
        }
    }

    #[test]
    fn path_reference_fixed_pose_rejects_uploads_before_and_after_admission() {
        let (mut seq, _guard) = Sequence::begin();
        let pose = PoseInputs::default();
        draw(&mut seq, &pose, (1, 1, 1), geometry());
        assert_eq!(draw(&mut seq, &pose, (2, 2, 2), geometry()), (1, 1, 1));
        drop(pose.changing());
        assert_eq!(seq.generation((2, 2, 2)), (2, 2, 2));
        assert_eq!(draw(&mut seq, &pose, (3, 3, 3), geometry()), (3, 3, 3));
        seq.offer(Some(&pose));
        drop(pose.changing());
        seq.record((4, 4, 4), true, geometry());
        assert_eq!(seq.generation((4, 4, 4)), (4, 4, 4));
        assert_eq!(draw(&mut seq, &pose, (5, 5, 5), geometry()), (5, 5, 5));
        let swap = PoseInputs::default();
        assert_eq!(draw(&mut seq, &swap, (6, 6, 6), geometry()), (6, 6, 6));
    }

    #[test]
    fn path_reference_fixed_pose_rejects_missing_evidence_and_skipped_draws() {
        let (mut seq, _guard) = Sequence::begin();
        let pose = PoseInputs::default();
        draw(&mut seq, &pose, (1, 1, 1), geometry());
        seq.record((2, 2, 2), true, geometry()); // no current actor dispatch
        assert_eq!(seq.generation((2, 2, 2)), (2, 2, 2));
        assert_eq!(draw(&mut seq, &pose, (3, 3, 3), geometry()), (3, 3, 3));
        assert_eq!(draw(&mut seq, &pose, (4, 4, 5), geometry()), (4, 4, 5));
        assert_eq!(draw(&mut seq, &pose, (6, 6, 6), geometry()), (6, 6, 6));
        seq.offer(Some(&pose));
        seq.record((7, 7, 7), false, geometry()); // a non-skin build
        assert_eq!(seq.generation((7, 7, 7)), (7, 7, 7));
        assert_eq!(draw(&mut seq, &pose, (8, 8, 8), geometry()), (7, 7, 7));
        seq.invalidate(); // a submitted static edit
        assert_eq!(seq.generation((8, 8, 8)), (8, 8, 8));
        assert_eq!(draw(&mut seq, &pose, (9, 9, 9), geometry()), (9, 9, 9));
        seq.offer(None); // unsupported live pose
        seq.record((10, 10, 10), true, geometry());
        assert_eq!(seq.generation((10, 10, 10)), (10, 10, 10));
    }

    #[test]
    fn path_reference_fixed_pose_scope_ends_on_capture_error() {
        let (mut seq, guard) = Sequence::begin();
        let pose = PoseInputs::default();
        let result: Result<(), ()> = (|| {
            let _held = guard;
            draw(&mut seq, &pose, (1, 1, 1), geometry());
            assert_eq!(draw(&mut seq, &pose, (2, 2, 2), geometry()), (1, 1, 1));
            Err(())?;
            Ok(())
        })();
        assert!(result.is_err());
        assert!(!seq.active());
        assert_eq!(seq.generation((2, 2, 2)), (2, 2, 2));
        assert_eq!(draw(&mut seq, &pose, (3, 3, 3), geometry()), (3, 3, 3));
    }
}
