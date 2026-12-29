//! Opt-in for close-up, ground-bound walkers in the generated wardrobe.
//! Preserve bone lengths and the trajectory. Move the articulated pose in
//! world vertical before the later hand solve. Never push a swing down.
use super::{BipPose, J_L_FOOT, J_R_FOOT, LIVE_POSE_JOINTS, Library, LivePosePool, actor_retarget::SoleMarks};
use super::{ChairPan, chair_support::ChairSupport};
use eo_sim::interaction::{InteractionPose, MeasuredChair, SeatSupport};
use glam::{Quat, Vec3, Vec4};
use std::collections::HashMap;

/// A fitted resident owns its own heel and toe levers. Never synthesize
/// missing markers from the generator or the nominal ankle height.
pub(super) fn fitted_soles(actor: &super::actor_retarget::ActorRest) -> Option<[SoleMarks; 2]> {
    Some([actor.sole_marks(J_L_FOOT)?, actor.sole_marks(J_R_FOOT)?])
}

/// The feed has already checked the installed venue, slot and generation.
/// An approach reservation alone is never a seated contact.
pub(super) fn measured_seat(pose: InteractionPose) -> Option<MeasuredChair> {
    let chair = pose.measured_chair?;
    let seat = pose.seat?;
    let stance = pose.seat_stance?;
    (seat.support == SeatSupport::Chair(chair.key)
        && stance.iter().all(|v| v.is_finite())).then_some(chair)
}

#[derive(Default)]
pub(super) struct Support {
    pub enabled: bool,
    indices: HashMap<u32, Vec<usize>>,
    marks: HashMap<u32, Option<[SoleMarks; 2]>>,
    rows: Vec<[f32; 4]>,
    pub(super) last: Option<f32>,
    pub(super) chair_exit: bool,
    chairs: HashMap<u64, ChairSupport>,
    pub(super) interiors: HashMap<u64, f32>,
}

impl Support {
    pub(super) fn forget_floor(&mut self, citizen_key: u64, states: &mut HashMap<u64, super::LiveSlotState>) {
        if self.interiors.remove(&citizen_key).is_some() {
            self.chairs.remove(&citizen_key);
            if let Some(slot) = states.get_mut(&citizen_key) {
                slot.live_motion = None;
                slot.measured_chair = None;
            }
        }
    }
}

impl LivePosePool {
    /// Opt in one generated or fitted resident on a surveyed flat interior. The floor
    /// is absolute world Y in metres, shared by the request and its rich
    /// state. A changed floor invalidates the old pan and contact history.
    /// Supply the measured pan separately and keep both through departure.
    pub fn set_citizen_interior_support(&mut self, citizen_key: u64, floor_y: Option<f32>) {
        let floor_y = floor_y.filter(|y| y.is_finite());
        if self.generated_support.interiors.get(&citizen_key).copied() == floor_y {
            return;
        }
        self.clear_interior_support(citizen_key);
        if let Some(y) = floor_y {
            self.generated_support.interiors.insert(citizen_key, y);
        }
    }

    pub(crate) fn has_measured_chair(&self, citizen_key: u64) -> bool {
        self.generated_support.interiors.contains_key(&citizen_key)
            && self.generated_support.chairs.contains_key(&citizen_key)
    }

    pub(super) fn clear_interior_support(&mut self, citizen_key: u64) {
        self.generated_support.forget_floor(citizen_key, &mut self.states);
    }

    /// Use the live solver's heel and toe history for generated walkers,
    /// then correct the vertical shoe envelope. Requires a continuous floor
    /// callback in the same coordinate system as the agent.
    pub fn set_generated_walk_support(&mut self, enabled: bool) {
        self.generated_support.enabled = enabled;
        self.generated_support.reset();
    }

    /// Retain the seated contact history for a generated resident standing up
    /// from a measured, fixed indoor chair. Generated support must be enabled.
    pub fn set_generated_chair_exit(&mut self, enabled: bool) {
        self.generated_support.chair_exit = enabled;
    }

    /// Register a measured fixed chair for one request's citizen_key. The
    /// pan is relative to that person's seat point, not the camera or mesh.
    /// Remove the mapping on release. A keyed pan takes precedence over
    /// the legacy, single-subject set_chair_support fallback.
    pub fn set_citizen_chair_support(&mut self, citizen_key: u64, pan: Option<ChairPan>) {
        // Replacing a measured placement cannot transfer the old chair's
        // cached entry or departure onto its replacement.
        if self.has_measured_chair(citizen_key)
            && let Some(slot) = self.states.get_mut(&citizen_key)
        {
            slot.measured_chair = None;
            slot.live_motion = None;
        }
        let Some(pan) = pan else {
            self.generated_support.chairs.remove(&citizen_key);
            return;
        };
        // Reuse the single-seat installer, keeping its private calibration
        // and model cache together. Only registration moves these values.
        let shared = std::mem::take(&mut self.chair_support);
        self.set_chair_support(Some(pan));
        let support = std::mem::replace(&mut self.chair_support, shared);
        self.generated_support.chairs.insert(citizen_key, support);
    }

    /// Last generated shoe correction, metres, for a single-walker replay.
    pub fn generated_walk_lift(&self) -> Option<f32> {
        self.generated_support.last
    }
}

// Generated outsoles use solid gear material below the cloth upper. Use the
// same indexed skin as the vertical envelope, irrespective of the paint.
fn sole_marks(lib: &Library, ids: &[usize], foot: usize) -> Option<SoleMarks> {
    let points = ids.iter().filter_map(|&id| {
        let vertex = &lib.vertices[id];
        let mut weights = [0u16; 2];
        for (joint, weight) in vertex.joints.into_iter().zip(vertex.weights) {
            if let Some(index) = usize::from(joint).checked_sub(foot).filter(|&i| i < 2) {
                weights[index] += u16::from(weight);
            }
        }
        (weights[0] + weights[1] == 255)
            .then_some((Vec3::from(vertex.pos), f32::from(weights[1]) / 255.))
    });
    let floor = points.clone().map(|(p, _)| p.y).min_by(f32::total_cmp)?;
    let tread = points.filter(|(p, _)| p.y <= floor + 0.012);
    let heel = tread.clone().min_by(|a, b| a.0.z.total_cmp(&b.0.z))?;
    let toe = tread.max_by(|a, b| a.0.z.total_cmp(&b.0.z))?;
    (toe.0.z - heel.0.z > 0.025).then_some([heel, toe])
}

fn lower_indices(lib: &Library, mesh: &crate::GpuMesh) -> Vec<usize> {
    let mut ids = Vec::new();
    for &id in &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize] {
        let ix = (i64::from(mesh.base_vertex) + i64::from(id)) as usize;
        if let Some(v) = lib.vertices.get(ix)
            && v.pos[1] < 0.20
            && v.joints.iter().all(|&j| usize::from(j) < LIVE_POSE_JOINTS)
        {
            ids.push(ix);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

impl Support {
    pub(super) fn interior_floor(&self, key: u64, rich_y: f32, root_y: f32) -> Option<f32> {
        self.interiors.get(&key).copied().filter(|&floor| floor == rich_y && floor == root_y)
    }

    pub(super) fn chair<'a>(&'a mut self, key: u64, fallback: &'a mut ChairSupport) -> &'a mut ChairSupport {
        if self.chairs.is_empty() {
            return fallback;
        }
        self.chairs.get_mut(&key).unwrap_or(fallback)
    }

    /// A model without both treads keeps the ordinary ankle solve.
    pub(super) fn walk_marks(
        &mut self,
        lib: &Library,
        model: u32,
        mesh: &crate::GpuMesh,
        bind: &[[f32; 3]],
        interior_floor: Option<f32>,
    ) -> Option<[SoleMarks; 2]> {
        if !(self.enabled || interior_floor.is_some()) || lib.generator.is_none() || bind.len() != LIVE_POSE_JOINTS {
            return None;
        }
        *self.marks.entry(model).or_insert_with(|| {
            let ids = self.indices.entry(model).or_insert_with(|| lower_indices(lib, mesh));
            Some([sole_marks(lib, ids, J_L_FOOT)?, sole_marks(lib, ids, J_R_FOOT)?])
        })
    }

    pub fn reset(&mut self) {
        self.indices.clear();
        self.marks.clear();
        self.last = None;
        // A library swap changes vertex indices, not the surveyed pan.
        for support in self.chairs.values_mut() {
            support.reset();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ground(
        &mut self,
        lib: &Library,
        model: u32,
        pose: &mut BipPose,
        bind: &[[f32; 3]],
        root: Vec3,
        rot: Quat,
        scale: f32,
        height: &impl Fn(f64, f64) -> f64,
    ) {
        self.last = None;
        if bind.len() != LIVE_POSE_JOINTS {
            return;
        }
        let ids = self.indices.entry(model).or_insert_with(|| {
            let mesh = &lib.meshes[lib.models[model as usize].meshes[0] as usize];
            lower_indices(lib, mesh)
        });
        if ids.is_empty() {
            return;
        }
        self.rows.clear();
        pose.write_skin_rows(bind, &mut self.rows);
        let mut lift = 0.0f32;
        for &id in ids.iter() {
            let v = &lib.vertices[id];
            let p = Vec3::from(v.pos).extend(1.);
            let mut local = Vec3::ZERO;
            for (j, w) in v.joints.into_iter().zip(v.weights) {
                if w == 0 {
                    continue;
                }
                let at = 3 * usize::from(j);
                let q = Vec3::from_array(std::array::from_fn(|k| {
                    Vec4::from(self.rows[at + k]).dot(p)
                }));
                local += q * (f32::from(w) / 255.);
            }
            let world = root + rot * (local * scale);
            let floor = height(f64::from(world.x), f64::from(world.z)) as f32;
            if !floor.is_finite() {
                return;
            }
            lift = lift.max(floor - world.y + 0.0001);
        }
        // A step or discontinuity this large requires a different leg solve.
        if lift > 0.12 {
            return;
        }
        let correction = rot.inverse() * (Vec3::Y * (lift / scale));
        for joint in &mut pose.pos {
            *joint += correction;
        }
        self.last = Some(lift);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentVertex, GpuMesh, GpuModel, M_ROLE_CLOTH, M_ROLE_GEAR};
    use crate::pose_pool::{J_L_THIGH, J_R_THIGH, J_PELVIS};

    fn pan(height: f32) -> Option<ChairPan> {
        ChairPan::new(&[[
            Vec3::new(-0.2, height, -0.2),
            Vec3::new(0., height, 0.2),
            Vec3::new(0.2, height, -0.2),
        ]])
    }

    #[test]
    fn citizen_chair_support_is_independent_of_order_and_model_caches() {
        let mut pool = LivePosePool::new(2);
        let mut lib = Library::default();
        let mut bind = [[0.; 3]; LIVE_POSE_JOINTS];
        bind[J_PELVIS] = [0., 0.54, 0.];
        let point = |joint: usize, pos| AgentVertex {
            pos, joints: [joint as u8, 0, 0, 0], weights: [255, 0, 0, 0], ..Default::default()
        };
        lib.vertices.push(point(J_PELVIS, [0., 0.42, 0.]));
        for (thigh, foot, x) in [(J_L_THIGH, J_L_FOOT, -0.09), (J_R_THIGH, J_R_FOOT, 0.09)] {
            bind[thigh] = [x, 0.53, 0.];
            bind[thigh + 1] = [x, 0.47, 0.35];
            bind[foot] = [x, 0.095, 0.40];
            bind[foot + 1] = [x, 0.04, 0.54];
            lib.vertices.push(point(foot, [x, 0.0, 0.4]));
        }
        lib.models.push(GpuModel::default());
        lib.meshes.push(GpuMesh { index_count: 3, ..Default::default() });
        lib.indices = vec![0, 1, 2];
        let height = |pool: &mut LivePosePool, key: u64| {
            let mut pose = BipPose::bind(&bind);
            let support = pool.generated_support.chair(key, &mut pool.chair_support);
            support.apply(&lib, 0, &mut pose, &bind, Vec3::ZERO, Quat::IDENTITY, 1.,
                Vec3::Y * 0.45, 0., 1., 1., 0.);
            pose.pos[J_PELVIS].y
        };
        assert_eq!(height(&mut pool, 1), 0.54);
        pool.set_citizen_chair_support(1, pan(0.01));
        pool.set_citizen_chair_support(2, pan(0.03));
        for (key, expected) in [(2, 0.60), (1, 0.58), (2, 0.60), (3, 0.54)] {
            assert!((height(&mut pool, key) - expected).abs() < 0.0001);
        }
        pool.generated_support.reset();
        assert!((height(&mut pool, 2) - 0.60).abs() < 0.0001);
        pool.set_citizen_chair_support(2, pan(0.02));
        assert!((height(&mut pool, 2) - 0.59).abs() < 0.0001);
        pool.set_citizen_chair_support(1, None);
        assert_eq!(height(&mut pool, 1), 0.54);
        assert!((height(&mut pool, 2) - 0.59).abs() < 0.0001);
        pool.set_citizen_chair_support(2, None);
        assert!(pool.generated_support.chairs.is_empty());
        assert_eq!(height(&mut pool, 2), 0.54);
        pool.set_chair_support(pan(0.01));
        assert!((height(&mut pool, 1) - 0.58).abs() < 0.0001);
    }

    #[test]
    fn fitted_room_uses_both_material_shoe_marks_without_generator_fallback() {
        use crate::pose_pool::actor_retarget::ActorRest;
        let rest = ActorRest::with_test_shoes(-0.03);
        let marks = fitted_soles(&rest).unwrap();
        for [heel, toe] in marks {
            assert_eq!(heel.0.y, -0.03);
            assert_eq!(toe.0.y, -0.03);
            assert!(heel.0.z < toe.0.z);
        }
        let unsupported = ActorRest::from_metres(rest.bind, rest.bind).unwrap();
        assert!(fitted_soles(&unsupported).is_none());
    }

    #[test]
    fn measured_seat_requires_the_claimed_chair_and_a_finite_aisle() {
        let id = MeasuredChair { venue: 7, slot: 2, key: 31, generation: 4 };
        let mut pose = InteractionPose { measured_chair: Some(id), ..Default::default() };
        assert_eq!(measured_seat(pose), None);
        pose.seat = Some(eo_sim::interaction::SeatTarget {
            point: [0., 0.45, 0.], yaw: 0., weight: 1., support: SeatSupport::Chair(31),
        });
        assert_eq!(measured_seat(pose), None);
        pose.seat_stance = Some([0.45, 0., 0.1]);
        assert_eq!(measured_seat(pose), Some(id));
        pose.measured_chair = Some(MeasuredChair { key: 30, ..id });
        assert_eq!(measured_seat(pose), None);
        pose.measured_chair = None;
        assert_eq!(measured_seat(pose), None);
        pose.measured_chair = Some(id);
        pose.seat_stance = Some([0.45, f32::NAN, 0.1]);
        assert_eq!(measured_seat(pose), None);
        pose.seat_stance = Some([0.45, 0., 0.1]);
        pose.seat.as_mut().unwrap().support = SeatSupport::Footrest { height_m: 0.2, radius_m: 0.25 };
        assert_eq!(measured_seat(pose), None);
    }

    #[test]
    fn interior_bindings_are_per_key_and_expire_on_floor_change_or_eviction() {
        let mut pool = LivePosePool::new(2);
        pool.set_citizen_interior_support(1, Some(8.25));
        pool.set_citizen_chair_support(1, pan(0.01));
        pool.set_citizen_interior_support(2, Some(12.));
        assert!(pool.has_measured_chair(1));
        assert!(!pool.has_measured_chair(2));
        assert!(!pool.generated_support.enabled && !pool.generated_support.chair_exit);
        let floor = |pool: &LivePosePool, key, rich, root| {
            pool.generated_support.interior_floor(key, rich, root)
        };
        assert_eq!(floor(&pool, 1, 8.25, 8.25), Some(8.25));
        assert_eq!(floor(&pool, 1, 8.25, 12.), None);
        assert_eq!(floor(&pool, 1, f32::NAN, 8.25), None);
        assert_eq!(floor(&pool, 2, 8.25, 8.25), None);
        assert_eq!(floor(&pool, 3, 8.25, 8.25), None);
        pool.set_citizen_interior_support(1, Some(8.25));
        assert!(pool.has_measured_chair(1));
        pool.set_citizen_interior_support(1, Some(12.));
        assert!(!pool.has_measured_chair(1));
        pool.set_citizen_chair_support(1, pan(0.02));
        pool.set_citizen_interior_support(1, None);
        assert!(!pool.generated_support.chairs.contains_key(&1));
        pool.set_citizen_interior_support(2, Some(f32::INFINITY));
        assert!(pool.generated_support.interiors.is_empty());
        pool.set_citizen_interior_support(1, Some(8.25));
        pool.set_citizen_chair_support(1, pan(0.01));
        pool.evaluate(&Library::default(), &[], 1., |_, _| unreachable!());
        assert!(!pool.has_measured_chair(1));
        assert!(pool.generated_support.interiors.is_empty());
    }

    #[test]
    fn generated_walk_marks_are_opt_in_and_cached_per_model() {
        let mut pool = LivePosePool::new(1);
        let mut lib = Library::default();
        let bind = [[0.; 3]; LIVE_POSE_JOINTS];
        for foot in [J_L_FOOT, J_R_FOOT] {
            for (x, z, joint, height, role) in [
                (-0.04, -0.06, foot, 0., M_ROLE_GEAR),
                (0.04, 0.16, foot + 1, 0., M_ROLE_GEAR),
                (0.04, 0.18, foot + 1, 0.022, M_ROLE_CLOTH),
            ] {
                lib.vertices.push(AgentVertex {
                    pos: [x, height, z],
                    joints: [joint as u8, 0, 0, 0],
                    weights: [255, 0, 0, 0],
                    tag: crate::tag_with_role(0, 0, role),
                    ..Default::default()
                });
            }
        }
        lib.indices = vec![0, 1, 2, 3, 4, 5];
        let mesh = GpuMesh { index_count: 6, ..Default::default() };
        let marks = |pool: &mut LivePosePool, lib: &Library, model, mesh: &GpuMesh| {
            pool.generated_support.walk_marks(lib, model, mesh, &bind, None)
        };
        assert!(marks(&mut pool, &lib, 0, &mesh).is_none());
        pool.set_generated_walk_support(true);
        assert!(marks(&mut pool, &lib, 0, &mesh).is_none());
        assert!(pool.generated_support.marks.is_empty());
        lib.generator = Some(crate::wardrobe::Generator::new(42));
        let first = marks(&mut pool, &lib, 0, &mesh).unwrap();
        for [heel, toe] in first {
            assert_eq!(heel, (Vec3::new(-0.04, 0., -0.06), 0.));
            assert_eq!(toe, (Vec3::new(0.04, 0., 0.16), 1.));
        }
        let partial = GpuMesh { index_count: 3, ..mesh };
        assert!(marks(&mut pool, &lib, 1, &partial).is_none());
        assert_eq!(marks(&mut pool, &lib, 0, &mesh), Some(first));
        assert_eq!(pool.generated_support.marks.len(), 2);
        pool.set_generated_walk_support(false);
        assert!(pool.generated_support.marks.is_empty());
        assert!(marks(&mut pool, &lib, 0, &mesh).is_none());
    }
}
