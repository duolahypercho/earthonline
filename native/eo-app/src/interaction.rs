//! Single on-foot focus resolver. Providers own reach and availability.
//! The HUD and the next input event consume the same winning identity.
use crate::house_interact::InteractTarget;
use eo_player::{CollisionWorld, Player, player::MountTarget, world::layer};
use eo_render::camera::Camera;
use eo_ui::InteractionHints;
use glam::{DVec3, Mat4};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Target {
    Mount(MountTarget),
    Part(usize, usize),
    Traffic(u64),
    Occupied(u32),
    Bus(u64, usize),
    House(InteractTarget),
    Door,
    Bed,
    Lift,
    Transit,
    Bench,
    Person(u32),
    Store(u32),
    Shelf(usize),
}

pub fn controlled_car(
    focused: Option<Target>,
    player: &Player,
    world: &CollisionWorld,
) -> Option<usize> {
    match player.mode {
        eo_player::Mode::Driving(i) => Some(i),
        eo_player::Mode::OnFoot => match focused {
            Some(Target::Mount(MountTarget::Car(i)) | Target::Part(i, _))
                if player.in_reach(world, i) =>
            {
                Some(i)
            }
            _ => None,
        },
        _ => None,
    }
}

#[derive(Default)]
pub(crate) struct Selection {
    pub target: Option<Target>,
    pub prompt: Option<(String, String)>,
    pub hints: InteractionHints,
}

#[derive(Copy, Clone)]
pub(crate) enum Hint {
    Direct,
    Discover,
}

struct Candidate {
    target: Target,
    uv: [f32; 2],
    score: f32,
    hint: Hint,
    prompt: Option<(String, String)>,
}

pub(crate) struct Focus<'a> {
    world: &'a CollisionWorld,
    eye: DVec3,
    forward: DVec3,
    hand: DVec3,
    projection: Mat4,
    aspect: f32,
    spatial: bool,
    candidates: Vec<Candidate>,
}

fn project(matrix: Mat4, at: DVec3) -> Option<[f32; 2]> {
    let p = matrix * at.as_vec3().extend(1.);
    if !p.is_finite() || p.w <= 0. || p.x.abs() >= p.w || p.y.abs() >= p.w {
        return None;
    }
    Some([0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w])
}

impl<'a> Focus<'a> {
    pub fn new(cam: &Camera, player: &Player, world: &'a CollisionWorld) -> Self {
        let mut camera = *cam;
        camera.jitter = [0.; 2];
        Self {
            world,
            forward: camera.forward().as_dvec3(),
            eye: camera.eye.as_dvec3(),
            hand: player.character.feet() + DVec3::Y * 1.1,
            projection: camera.view_proj_rel(),
            aspect: camera.aspect,
            spatial: eo_data::drive_next::on("interaction-hints"),
            candidates: Vec::new(),
        }
    }

    fn clear(&self, origin: DVec3, at: DVec3) -> bool {
        let d = at - origin;
        // Stop just short of the anchor so a panel doesn't occlude its own handle.
        let len = d.length() - 0.16;
        len <= 0.
            || self
                .world
                .raycast(
                    origin,
                    d.normalize(),
                    len,
                    layer::WORLD | layer::STREET | layer::VERTICAL_FACE,
                    None,
                )
                .is_none()
    }

    /// Submit only an actionable, physically reachable object. Camera distance
    /// is never a substitute for the provider's reach check.
    pub fn offer(
        &mut self,
        target: Target,
        at: DVec3,
        hint: Hint,
        key: &str,
        label: impl FnOnce() -> String,
    ) {
        self.offer_aimed(target, at, hint, key, None, label)
    }

    pub fn ray(&self) -> (DVec3, DVec3) {
        (self.eye, self.forward)
    }

    pub fn offer_aimed(
        &mut self,
        target: Target,
        at: DVec3,
        hint: Hint,
        key: &str,
        hit: Option<f64>,
        label: impl FnOnce() -> String,
    ) {
        let uv = project(self.projection, at - self.eye);
        if self.spatial && uv.is_none() {
            return;
        }
        let uv = uv.unwrap_or([-1., -1.]);
        let miss = ((uv[0] - 0.5) * self.aspect).hypot(uv[1] - 0.5);
        let radius = match target {
            Target::Mount(_) | Target::Traffic(_) | Target::Bus(..) | Target::Occupied(_) => 0.31,
            Target::Bench | Target::Bed | Target::Lift | Target::Person(_) => 0.25,
            _ => 0.18,
        };
        let aimed = !self.spatial || hit.is_some() || miss <= radius;
        if !aimed && matches!(hint, Hint::Direct) {
            return;
        }
        if !self.clear(self.hand, at) || (self.spatial && !self.clear(self.eye, at)) {
            return;
        }
        self.candidates.push(Candidate {
            target,
            uv,
            hint,
            score: hit.map_or(miss + self.hand.distance(at) as f32 * 0.008, |d| {
                -1.0 + d as f32 * 0.01
            }),
            prompt: aimed.then(|| (key.to_owned(), label())),
        });
    }

    #[cfg(test)]
    pub fn enable_spatial(&mut self) {
        self.spatial = true;
    }

    pub fn mounts(
        &mut self,
        player: &Player,
        access: &crate::car_access::CarAccess,
        ready: impl Fn(usize) -> bool,
    ) {
        let world = self.world;
        for (i, at, _) in player.reachable_bicycles(world) {
            self.offer(
                Target::Mount(MountTarget::Bicycle(i)),
                at,
                Hint::Direct,
                "F",
                || "Ride".into(),
            );
        }
        for (i, car) in player.vehicles.iter().enumerate() {
            if !player.in_reach(world, i) {
                continue;
            }
            if let Some((k, at, label)) = access.part_hint(player, world, i) {
                self.offer(Target::Part(i, k), at, Hint::Direct, "F", || label.into());
            } else if ready(i) {
                let datum = car.datum(world);
                let rotation = car.pose(world).1;
                let local = rotation.inverse() * (self.hand - datum);
                let half = car.spec.width * 0.5;
                let at = datum + rotation * DVec3::new(local.x.signum() * half, 1.0, 0.0);
                if at.distance(self.hand) <= eo_player::tuning::VEHICLE_INTERACT_RANGE_M {
                    self.offer(
                        Target::Mount(MountTarget::Car(i)),
                        at,
                        Hint::Direct,
                        "F",
                        || "Enter".into(),
                    );
                }
            }
        }
    }

    pub fn lifts(&mut self, player: &Player) -> Option<(String, String)> {
        let prompt = player
            .lift_hud(self.world)
            .map(|h| crate::play::format_lift_hud_prompt(&h))
            .or_else(|| {
                player
                    .lift_prompt(self.world)
                    .map(|p| ("E".into(), crate::fade::prompt_text(&p)))
            })
            .or_else(|| {
                player
                    .lift_choice(self.world)
                    .map(|(o, n)| ("E".into(), crate::fade::choice_text(&o, &n)))
            })?;
        if let Some(at) = player.lift_anchor(self.world) {
            self.offer(Target::Lift, at, Hint::Discover, &prompt.0, || prompt.1);
            None
        } else {
            Some(prompt)
        }
    }

    pub fn finish(mut self) -> Selection {
        self.candidates.sort_by(|a, b| a.score.total_cmp(&b.score));
        let mut result = Selection::default();
        for c in self.candidates {
            if result.target.is_none() && c.prompt.is_some() {
                result.target = Some(c.target);
                result.prompt = c.prompt;
                result.hints.anchor = self.spatial.then_some(c.uv);
            } else if self.spatial
                && matches!(c.hint, Hint::Discover)
                && result.hints.dots.len() < 3
                && result
                    .hints
                    .anchor
                    .iter()
                    .chain(&result.hints.dots)
                    .all(|p| ((c.uv[0] - p[0]) * self.aspect).hypot(c.uv[1] - p[1]) > 0.075)
            {
                result.hints.dots.push(c.uv);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_player::{
        Mode, StepInput,
        world::{BuildingSet, GroundProvider},
    };
    use std::sync::Arc;
    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.
        }
    }

    fn scene() -> (CollisionWorld, Player, Camera) {
        let mut world =
            CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::new(vec![], 0.)), 1);
        let mut player = Player::new(DVec3::ZERO, 0.);
        for _ in 0..10 {
            player.fixed_step(&mut world, &StepInput::default());
        }
        (
            world,
            player,
            Camera::new(glam::Vec3::Y * 1.1, 0., 0., 16. / 9.),
        )
    }

    #[test]
    fn interaction_wall_blocks_both_action_and_discovery() {
        use eo_player::world::{DeckPart, Decks};
        let wall = DeckPart {
            barrier: vec![
                [[-2., 0., -0.6], [2., 0., -0.6], [2., 3., -0.6]],
                [[-2., 0., -0.6], [2., 3., -0.6], [-2., 3., -0.6]],
            ],
            ..Default::default()
        };
        let buildings = BuildingSet::new(vec![], 0.).with_decks(Decks {
            parts: vec![wall],
            ..Default::default()
        });
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
        let mut player = Player::new(DVec3::ZERO, 0.);
        player.fixed_step(&mut world, &StepInput::default());
        let cam = Camera::new(glam::Vec3::Y * 1.1, 0., 0., 16. / 9.);
        let mut f = Focus::new(&cam, &player, &world);
        f.enable_spatial();
        for x in [0., 0.7] {
            f.offer(
                Target::Door,
                DVec3::new(x, 1.1, -1.2),
                Hint::Discover,
                "E",
                || "Open".into(),
            );
        }
        let result = f.finish();
        assert_eq!(result.target, None);
        assert!(result.hints.dots.is_empty());
    }

    #[test]
    fn interaction_discovery_is_quiet_and_only_one_action_expands() {
        let (world, player, cam) = scene();
        let mut f = Focus::new(&cam, &player, &world);
        f.spatial = true;
        let mut offer = |x, hint, id| {
            f.offer(
                Target::Shelf(id),
                DVec3::new(x, 1.1, -1.),
                hint,
                "E",
                || "Inspect".into(),
            )
        };
        offer(0.6, Hint::Direct, 0);
        offer(-0.6, Hint::Discover, 1);
        offer(-0.61, Hint::Discover, 2);
        offer(0.05, Hint::Discover, 3);
        offer(0., Hint::Discover, 4);
        offer(12., Hint::Discover, 5);
        f.offer(
            Target::Door,
            DVec3::new(0., 1.1, 1.),
            Hint::Discover,
            "E",
            || "Open".into(),
        );
        let result = f.finish();
        assert_eq!(result.target, Some(Target::Shelf(4)));
        assert_eq!(result.hints.dots.len(), 1);
        assert_eq!(result.hints.anchor, Some([0.5, 0.5]));
    }

    #[test]
    fn interaction_two_cars_uses_aimed_id_across_stepless_frame() {
        let (mut world, mut player, mut cam) = scene();
        player.spawn_vehicle(&mut world, -1.75, 0., 0.);
        let id = player.spawn_vehicle(&mut world, 2.4, 0., 0.);
        cam.yaw = std::f32::consts::FRAC_PI_2;
        assert_eq!(player.nearby_vehicle(&world), Some(0));
        let mut f = Focus::new(&cam, &player, &world);
        f.spatial = true;
        f.mounts(&player, &Default::default(), |_| true);
        let chosen = f.finish();
        assert_eq!(chosen.target, Some(Target::Mount(MountTarget::Car(id))));
        assert_eq!(chosen.prompt, Some(("F".into(), "Enter".into())));
        let Some(Target::Mount(mount)) = chosen.target else {
            panic!()
        };
        player.mount_target = Some(mount);
        assert_eq!(
            player.advance(
                &mut world,
                &StepInput {
                    vehicle_toggle: true,
                    ..Default::default()
                },
                0.
            ),
            0
        );
        player.advance(&mut world, &StepInput::default(), 0.02);
        assert_eq!(player.mode, Mode::Driving(id));
    }

    #[test]
    fn interaction_bike_cannot_be_mounted_from_a_distant_camera() {
        let (mut world, mut player, mut cam) = scene();
        player.spawn_vehicle(&mut world, -2., 0., 0.);
        crate::bicycle::spawn_beside(&mut player, &mut world, 0).unwrap();
        let (i, at, _) = player.reachable_bicycles(&world).next().unwrap();
        cam.eye = at.as_vec3() + glam::Vec3::Z;
        let resolve = |player: &Player| {
            let mut f = Focus::new(&cam, player, &world);
            f.enable_spatial();
            f.mounts(player, &Default::default(), |_| false);
            f.finish().target
        };
        assert_eq!(
            resolve(&player),
            Some(Target::Mount(MountTarget::Bicycle(i)))
        );
        player.character.teleport_feet(DVec3::X * 20.);
        assert_eq!(resolve(&player), None);
    }

    #[test]
    fn interaction_camera_cannot_extend_reach_or_redirect_a_stale_tap() {
        let (mut world, mut player, mut cam) = scene();
        player.spawn_vehicle(&mut world, 1.9, 0., 0.);
        let far = player.spawn_vehicle(&mut world, -12., 0., 0.);
        cam.eye.x = -10.;
        cam.yaw = -std::f32::consts::FRAC_PI_2;
        let mut f = Focus::new(&cam, &player, &world);
        f.spatial = true;
        f.mounts(&player, &Default::default(), |_| true);
        assert!(f.finish().target.is_none());
        player.mount_target = Some(MountTarget::Car(far));
        player.advance(
            &mut world,
            &StepInput {
                vehicle_toggle: true,
                ..Default::default()
            },
            0.02,
        );
        assert_eq!(player.mode, Mode::OnFoot);
        assert!(player.mount_target.is_none());
    }
}
