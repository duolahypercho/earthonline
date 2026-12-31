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
    Sign(Sign),
    Ride,
}

impl Target {
    fn requires_hold(self) -> bool {
        matches!(self, Self::Traffic(_) | Self::Occupied(_) | Self::Store(_))
    }

    pub fn vehicle(self) -> bool {
        matches!(
            self,
            Self::Mount(_)
                | Self::Part(..)
                | Self::Traffic(_)
                | Self::Occupied(_)
                | Self::Bus(..)
                | Self::Ride
        )
    }
}

pub const HOLD_SECONDS: f64 = 0.75;

/// Only a fresh press can arm a hold. Losing focus, releasing, or completing
/// consumes that press, even when a different object is now in the same spot.
#[derive(Default)]
pub struct Interaction {
    pub focused: Option<Target>,
    pending: Option<(Target, f64)>,
    reading: Option<Sign>,
}

impl Interaction {
    pub fn input(&mut self, pressed: bool, down: bool, dt: f64, threshold: f64) -> Option<Target> {
        let target = self.focused;
        if pressed || !down {
            self.pending = None;
        }
        if pressed {
            let action = target?;
            if !action.requires_hold() {
                if let Target::Sign(sign) = action {
                    self.reading = (self.reading != Some(sign)).then_some(sign);
                }
                return Some(action);
            }
            if down {
                self.pending = Some((action, 0.0));
            }
            return None;
        }
        let (armed, elapsed) = self.pending.as_mut()?;
        if Some(*armed) != target {
            self.pending = None;
            return None;
        }
        *elapsed += dt.max(0.0);
        if *elapsed < threshold {
            return None;
        }
        self.pending = None;
        target
    }

    pub fn present(&mut self, selected: &mut Selection, key: &str, threshold: f64) {
        if self.focused != selected.target {
            self.pending = None;
            self.reading = None;
        }
        self.focused = selected.target;
        let (Some(target), Some((badge, label))) = (selected.target, selected.prompt.as_mut())
        else {
            return;
        };
        if matches!(target, Target::Lift | Target::Transit) && badge != "F" {
            // The lift's numbered floor selector and walk-up instructions remain available.
            *label = label.replace("(F: ride)", &format!("({key}: ride)"));
            return;
        }
        *badge = key.into();
        if let Target::Sign(sign) = target
            && self.reading == Some(sign)
        {
            *label = sign.text.into();
        }
        if target.requires_hold() {
            *label = format!("Hold to {label}");
            selected.hints.hold = Some(
                self.pending
                    .map_or(0.0, |(_, t)| (t / threshold).clamp(0., 1.) as f32),
            );
        }
    }
}

/// A sign keeps its identity across tile uploads. The text is the printed face,
/// never a rule inferred from nearby curbs or a player's location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sign {
    pub at: [u32; 3],
    pub text: &'static str,
}

pub(crate) fn lift_prompt(player: &Player, world: &CollisionWorld) -> Option<(String, String)> {
    player
        .lift_hud(world)
        .map(|h| crate::play::format_lift_hud_prompt(&h))
        .or_else(|| {
            player
                .lift_prompt(world)
                .map(|p| ("F".into(), crate::fade::prompt_text(&p)))
        })
        .or_else(|| {
            player
                .lift_choice(world)
                .map(|(o, n)| ("F".into(), crate::fade::choice_text(&o, &n)))
        })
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

/// Bind the tap to this mount until the next simulation tick. A failed
/// recheck must never substitute a nearer car.
pub(crate) fn select_mount(
    focused: Option<Target>,
    player: &mut Player,
    access: &mut crate::car_access::CarAccess,
    entry: bool,
) -> bool {
    let mount = match focused {
        Some(Target::Mount(mount)) => mount,
        Some(Target::Part(i, k)) if entry => {
            access.selected_part = Some((i, k));
            MountTarget::Car(i)
        }
        _ => return false,
    };
    player.mount_target = Some(mount);
    true
}

#[derive(Clone, Default)]
pub(crate) struct Selection {
    pub target: Option<Target>,
    pub prompt: Option<(String, String)>,
    pub hints: InteractionHints,
}

impl Selection {
    /// The label and screen-space hints always belong to the same view.
    pub fn apply(self, hud: &mut eo_ui::HudState) {
        hud.prompt = self.prompt;
        hud.interaction = self.hints;
    }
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
    pub fn offer(&mut self, target: Target, at: DVec3, hint: Hint, label: impl FnOnce() -> String) {
        self.offer_aimed(target, at, hint, None, label)
    }

    pub fn ray(&self) -> (DVec3, DVec3) {
        (self.eye, self.forward)
    }

    pub fn offer_aimed(
        &mut self,
        target: Target,
        at: DVec3,
        hint: Hint,
        hit: Option<f64>,
        label: impl FnOnce() -> String,
    ) {
        self.offer_control(target, at, hint, "F", hit, label)
    }

    pub fn offer_control(
        &mut self,
        target: Target,
        at: DVec3,
        hint: Hint,
        key: &str,
        hit: Option<f64>,
        label: impl FnOnce() -> String,
    ) {
        // Changing the label layout must not keep a hold armed behind the camera.
        let Some(uv) = project(self.projection, at - self.eye) else {
            return;
        };
        let miss = ((uv[0] - 0.5) * self.aspect).hypot(uv[1] - 0.5);
        let radius = match target {
            Target::Mount(_) | Target::Traffic(_) | Target::Bus(..) | Target::Occupied(_) => 0.31,
            Target::Bench | Target::Bed | Target::Lift | Target::Person(_) => 0.25,
            _ => 0.18,
        };
        let aimed = hit.is_some() || miss <= radius;
        if !aimed && matches!(hint, Hint::Direct) {
            return;
        }
        if !self.clear(self.hand, at) || !self.clear(self.eye, at) {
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
                || "Ride".into(),
            );
        }
        for i in 0..player.vehicles.len() {
            if !player.in_reach(world, i) {
                continue;
            }
            if let Some((k, at, label)) = access.part_hint(player, world, i) {
                self.offer(Target::Part(i, k), at, Hint::Direct, || label.into());
            } else if ready(i) {
                self.car(player, i);
            }
        }
    }

    fn car(&mut self, player: &Player, i: usize) {
        let car = &player.vehicles[i];
        let datum = car.datum(self.world);
        let rotation = car.pose(self.world).1;
        let local = rotation.inverse() * (self.hand - datum);
        let half = car.spec.width * 0.5;
        let at = datum + rotation * DVec3::new(local.x.signum() * half, 1.0, 0.0);
        if at.distance(self.hand) <= eo_player::tuning::VEHICLE_INTERACT_RANGE_M {
            self.offer(Target::Mount(MountTarget::Car(i)), at, Hint::Direct, || "Enter".into());
        }
    }

    /// The wire toggle carries no slot. Only the server-assigned car can be offered.
    pub fn network(mut self, player: &Player) -> Selection {
        if player.mode != eo_player::Mode::OnFoot {
            return Selection { target: Some(Target::Ride), ..Selection::default() };
        }
        if let Some(prompt) = self.lifts(player) {
            return Selection { target: Some(Target::Lift), prompt: Some(prompt), ..Selection::default() };
        }
        if player.lift.is_none() && player.vehicles.len() == 1 && player.in_reach(self.world, 0) {
            self.car(player, 0);
        }
        self.finish()
    }

    /// An unanchored station message is feedback, not an extra action.
    pub fn transit(&mut self, station: &crate::subway_life::SubwayLife) -> Option<(String, String)> {
        let (key, label) = station.hud_prompt()?;
        let Some((target, at)) = station.prompt_anchor() else {
            return Some((key, label));
        };
        if target == Target::Bench {
            self.offer(target, at, Hint::Discover, || "Sit".into());
        } else {
            self.offer_control(target, at, Hint::Discover, &key, None, || label);
        }
        None
    }

    pub fn lifts(&mut self, player: &Player) -> Option<(String, String)> {
        let prompt = lift_prompt(player, self.world)?;
        if let Some(at) = player.lift_anchor(self.world) {
            self.offer_control(Target::Lift, at, Hint::Discover, &prompt.0, None, || {
                prompt.1
            });
            None
        } else {
            Some(prompt)
        }
    }

    /// Resolve only actions that the player can perform now. The winning
    /// identity and the prompt travel together to input and to the HUD.
    pub fn resolve(
        mut self,
        player: &Player,
        house: Option<&crate::house_interact::HouseInteraction>,
        station: Option<&crate::subway_life::SubwayLife>,
        offer: impl FnOnce(&mut Self) -> Option<(String, String)>,
    ) -> Selection {
        if player.mode != eo_player::Mode::OnFoot || player.aboard.is_some() {
            return Selection::default();
        }
        if house.is_some_and(|h| h.is_seated()) {
            return Selection {
                target: Some(Target::House(InteractTarget::StandUp)),
                prompt: Some(("F".into(), "Stand up".into())),
                ..Default::default()
            };
        }
        if player.riding() {
            return Selection {
                target: Some(Target::Ride),
                prompt: player
                    .walk_in_prompt(self.world)
                    .map(|p| ("F".into(), p.into())),
                ..Default::default()
            };
        }
        if station.is_some_and(|s| s.bench_sit_phase() == crate::subway_life::BenchSitPhase::Seated)
        {
            return Selection {
                target: Some(Target::Bench),
                prompt: Some(("F".into(), "Stand up".into())),
                ..Default::default()
            };
        }
        if let Some(prompt) = self.lifts(player) {
            return Selection {
                target: Some(Target::Lift),
                prompt: Some(prompt),
                ..Default::default()
            };
        }
        if let Some(prompt) = station.and_then(|s| self.transit(s)) {
            return Selection { prompt: Some(prompt), ..Default::default() };
        }
        // A status message that replaces a prompt must also remove its target.
        if let Some(message) = house
            .and_then(|h| h.feedback())
            .or_else(|| offer(&mut self))
        {
            return Selection {
                prompt: Some(message),
                ..Default::default()
            };
        }
        self.finish()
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
            f.offer(Target::Shelf(id), DVec3::new(x, 1.1, -1.), hint, || {
                "Inspect".into()
            })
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
            || "Open".into(),
        );
        let result = f.finish();
        assert_eq!(result.target, Some(Target::Shelf(4)));
        assert_eq!(result.hints.dots.len(), 1);
        assert_eq!(result.hints.anchor, Some([0.5, 0.5]));
    }

    #[test]
    fn interaction_network_offers_only_the_assigned_car_in_view_and_reach() {
        let (mut world, mut player, mut cam) = scene();
        let id = player.spawn_vehicle(&mut world, 2.4, 0., 0.);
        let choose = |player: &Player, cam: &Camera| {
            let mut focus = Focus::new(cam, player, &world);
            focus.enable_spatial();
            focus.network(player)
        };
        cam.yaw = std::f32::consts::FRAC_PI_2;
        let car = choose(&player, &cam);
        assert_eq!(car.target, Some(Target::Mount(MountTarget::Car(id))));
        assert!(car.hints.anchor.is_some());
        cam.yaw *= -1.;
        assert!(choose(&player, &cam).target.is_none());
        cam.yaw *= -1.;
        player.character.teleport_feet(DVec3::X * 20.);
        assert!(choose(&player, &cam).target.is_none());
    }

    #[test]
    fn interaction_hud_keeps_the_full_snapshot_and_clears_lost_focus() {
        let (world, player, cam) = scene();
        let mut focus = Focus::new(&cam, &player, &world);
        focus.enable_spatial();
        focus.offer(Target::Store(7), DVec3::new(0., 1.1, -1.2), Hint::Discover, || "rob store".into());
        focus.offer(Target::Door, DVec3::new(0.7, 1.1, -1.2), Hint::Discover, || "Open".into());
        let mut state = Interaction::default();
        let selected = focus.finish();
        state.present(&mut selected.clone(), "E", HOLD_SECONDS);
        assert_eq!(state.input(true, true, 0., HOLD_SECONDS), None);
        assert_eq!(state.input(false, true, HOLD_SECONDS * 0.5, HOLD_SECONDS), None);
        let mut next = selected;
        state.present(&mut next, "E", HOLD_SECONDS);
        let mut hud = eo_ui::HudState::default();
        next.apply(&mut hud);
        assert_eq!(hud.prompt, Some(("E".into(), "Hold to rob store".into())));
        assert_eq!(hud.interaction.anchor, Some([0.5, 0.5]));
        assert_eq!(hud.interaction.dots.len(), 1);
        assert_eq!(hud.interaction.hold, Some(0.5));
        Selection::default().apply(&mut hud);
        assert_eq!(hud.prompt, None);
        assert_eq!(hud.interaction, InteractionHints::default());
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
        let mut chosen = f.finish();
        let mut state = Interaction::default();
        state.present(&mut chosen, "F", HOLD_SECONDS);
        assert_eq!(chosen.target, Some(Target::Mount(MountTarget::Car(id))));
        assert_eq!(chosen.prompt, Some(("F".into(), "Enter".into())));
        let mut raw = eo_player::input::RawInput::default();
        raw.held.insert("KeyF".to_owned());
        let frame = eo_player::input::ActionMap::default().resolve_play(&mut raw, 0.01, true);
        use eo_player::input::Action::Interact;
        let Some(Target::Mount(mount)) = state.input(
            frame.tapped(Interact),
            frame.held(Interact),
            0.01,
            HOLD_SECONDS,
        ) else {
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

    fn present(state: &mut Interaction, target: Target) -> Selection {
        let mut choice = Selection {
            target: Some(target),
            prompt: Some(("F".into(), "use".into())),
            ..Default::default()
        };
        state.present(&mut choice, "F", HOLD_SECONDS);
        choice
    }

    #[test]
    fn interaction_tap_dispatches_once_and_never_repeats() {
        let mut state = Interaction::default();
        for target in [
            Target::Person(8),
            Target::Shelf(1),
            Target::Bed,
            Target::Bench,
            Target::Door,
            Target::Transit,
            Target::Lift,
            Target::Bus(3, 1),
            Target::Mount(MountTarget::Bicycle(4)),
            Target::Mount(MountTarget::Boat(2)),
            Target::Mount(MountTarget::Car(7)),
            Target::Part(7, 2),
            Target::Ride,
            Target::House(InteractTarget::StandUp),
        ] {
            let selected = present(&mut state, target);
            assert_eq!(selected.hints.hold, None);
            assert_eq!(state.input(true, true, 0., HOLD_SECONDS), Some(target));
            assert_eq!(state.input(false, true, 1., HOLD_SECONDS), None);
            assert_eq!(state.input(false, false, 0., HOLD_SECONDS), None);
            assert_eq!(state.input(true, false, 0., HOLD_SECONDS), Some(target));
        }
    }

    #[test]
    fn interaction_theft_requires_a_continuous_hold_on_one_identity() {
        let mut state = Interaction::default();
        for target in [Target::Traffic(1), Target::Occupied(2), Target::Store(3)] {
            let choice = present(&mut state, target);
            assert_eq!(choice.prompt.unwrap().1, "Hold to use");
            assert_eq!(choice.hints.hold, Some(0.));
            assert_eq!(state.input(true, false, 1., HOLD_SECONDS), None);
            assert_eq!(state.input(true, true, 0., HOLD_SECONDS), None);
            assert_eq!(state.input(false, true, 0.375, HOLD_SECONDS), None);
            assert_eq!(present(&mut state, target).hints.hold, Some(0.5));
            assert_eq!(state.input(false, false, 1., HOLD_SECONDS), None);
            assert_eq!(present(&mut state, target).hints.hold, Some(0.));
            assert_eq!(state.input(true, true, 0., HOLD_SECONDS), None);
            assert_eq!(state.input(false, true, 0.74, HOLD_SECONDS), None);
            assert_eq!(state.input(false, true, 0.02, HOLD_SECONDS), Some(target));
            assert_eq!(state.input(false, true, 2., HOLD_SECONDS), None);
        }
    }

    #[test]
    fn interaction_switching_targets_or_losing_focus_consumes_the_press() {
        let mut state = Interaction::default();
        for next in [Some(Target::Traffic(8)), Some(Target::Person(2)), None] {
            present(&mut state, Target::Traffic(7));
            assert_eq!(state.input(true, true, 0., HOLD_SECONDS), None);
            assert_eq!(state.input(false, true, 0.70, HOLD_SECONDS), None);
            state.present(
                &mut Selection {
                    target: next,
                    ..Default::default()
                },
                "F",
                HOLD_SECONDS,
            );
            assert_eq!(state.input(false, true, 0.2, HOLD_SECONDS), None);
            present(&mut state, Target::Traffic(7));
            assert_eq!(state.input(false, true, 1., HOLD_SECONDS), None);
        }
    }

    #[test]
    fn interaction_read_sign_toggles_and_closes_on_focus_loss() {
        let target = Target::Sign(Sign {
            at: [0; 3],
            text: "No parking",
        });
        let mut state = Interaction::default();
        present(&mut state, target);
        for text in ["No parking", "use", "No parking"] {
            assert_eq!(state.input(true, false, 0., HOLD_SECONDS), Some(target));
            assert_eq!(present(&mut state, target).prompt.unwrap().1, text);
        }
        state.present(&mut Selection::default(), "F", HOLD_SECONDS);
        assert_eq!(present(&mut state, target).prompt.unwrap().1, "use");
    }

    #[test]
    fn door_pick_takes_the_nearest_handle_in_front() {
        let (world, player, cam) = scene();
        let own = Target::Mount(MountTarget::Car(0));
        let traffic = Target::Traffic(17);
        let pick = |own_z, traffic_z| {
            let mut f = Focus::new(&cam, &player, &world);
            f.enable_spatial();
            f.offer(own, DVec3::new(0., 1.1, own_z), Hint::Direct, || {
                "Enter".into()
            });
            f.offer(
                traffic,
                DVec3::new(0., 1.1, traffic_z),
                Hint::Direct,
                || "steal car".into(),
            );
            f.finish().target
        };
        assert_eq!(pick(1., 1.), None);
        assert_eq!(pick(-1., 1.), Some(own));
        assert_eq!(pick(-2., -1.2), Some(traffic));
        assert_eq!(pick(-1., -1.5), Some(own));
        assert_eq!(pick(0.9, -1.5), Some(traffic));
    }

    #[test]
    fn interaction_action_and_prompt_use_one_target_in_both_presentations() {
        for spatial in [false, true] {
            let (mut world, mut player, mut cam) = scene();
            player.spawn_vehicle(&mut world, -1.75, 0., 0.);
            let id = player.spawn_vehicle(&mut world, 2.4, 0., 0.);
            cam.yaw = std::f32::consts::FRAC_PI_2;
            let mut state = Interaction::default();
            let mut access = crate::car_access::CarAccess::default();
            let mut focus = Focus::new(&cam, &player, &world);
            focus.spatial = spatial;
            let mut shown = focus.resolve(&player, None, None, |focus| {
                focus.mounts(&player, &access, |_| true);
                None
            });
            state.present(&mut shown, "E", HOLD_SECONDS);
            assert_eq!(shown.prompt, Some(("E".into(), "Enter".into())));
            assert_eq!(shown.hints.anchor.is_some(), spatial);
            assert_eq!(shown.target, Some(Target::Mount(MountTarget::Car(id))));
            let tap = state.input(true, false, 0., HOLD_SECONDS);
            assert!(select_mount(tap, &mut player, &mut access, true));
            assert_eq!(controlled_car(shown.target, &player, &world), Some(id));
            player.advance(
                &mut world,
                &StepInput {
                    vehicle_toggle: true,
                    ..Default::default()
                },
                0.,
            );
            player.advance(&mut world, &StepInput::default(), 0.02);
            assert_eq!(player.mode, Mode::Driving(id));
        }
    }

    #[test]
    fn interaction_status_consumes_a_hold_without_exposing_a_hidden_target() {
        let (world, player, cam) = scene();
        let mut state = Interaction::default();
        let target = Target::Traffic(47);
        present(&mut state, target);
        assert_eq!(state.input(true, true, 0., HOLD_SECONDS), None);
        let mut focus = Focus::new(&cam, &player, &world);
        focus.enable_spatial();
        let mut shown = focus.resolve(&player, None, None, |f| {
            f.offer(target, DVec3::new(0., 1.1, -1.), Hint::Direct, || {
                "steal car".into()
            });
            Some(("!".into(), "Locked".into()))
        });
        state.present(&mut shown, "F", HOLD_SECONDS);
        assert_eq!(shown.prompt, Some(("!".into(), "Locked".into())));
        assert_eq!(shown.target, None);
        assert_eq!(shown.hints, InteractionHints::default());
        assert_eq!(state.input(true, true, 0., HOLD_SECONDS), None);
        present(&mut state, target);
        assert_eq!(
            state.input(false, true, HOLD_SECONDS * 2., HOLD_SECONDS),
            None
        );
    }

    #[test]
    fn interaction_rejects_a_stale_mount_even_with_another_in_reach() {
        let (mut world, mut player, mut cam) = scene();
        player.spawn_vehicle(&mut world, -1.75, 0., 0.);
        let id = player.spawn_vehicle(&mut world, 2.4, 0., 0.);
        cam.yaw = std::f32::consts::FRAC_PI_2;
        let mut access = crate::car_access::CarAccess::default();
        let mut focus = Focus::new(&cam, &player, &world);
        focus.enable_spatial();
        let mut selected = focus.resolve(&player, None, None, |f| {
            f.mounts(&player, &access, |_| true);
            None
        });
        assert_eq!(selected.target, Some(Target::Mount(MountTarget::Car(id))));
        let mut state = Interaction::default();
        state.present(&mut selected, "F", HOLD_SECONDS);
        player.character.teleport_feet(-DVec3::X * 3.5);
        assert!(player.in_reach(&world, 0));
        assert!(!player.in_reach(&world, id));
        assert_eq!(controlled_car(selected.target, &player, &world), None);
        let tap = state.input(true, false, 0., HOLD_SECONDS);
        assert!(select_mount(tap, &mut player, &mut access, true));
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
        assert!(!select_mount(
            Some(Target::Traffic(4)),
            &mut player,
            &mut access,
            true
        ));
        assert!(player.mount_target.is_none());
    }

    #[test]
    fn interaction_looking_away_cancels_the_hold_in_both_presentations() {
        let (world, player, mut cam) = scene();
        for spatial in [false, true] {
            let mut state = Interaction::default();
            let mut resolve = |yaw| {
                cam.yaw = yaw;
                let mut focus = Focus::new(&cam, &player, &world);
                focus.spatial = spatial;
                focus.resolve(&player, None, None, |f| {
                    f.offer(
                        Target::Traffic(17),
                        DVec3::new(0., 1.1, -1.),
                        Hint::Direct,
                        || "steal car".into(),
                    );
                    None
                })
            };
            let mut here = resolve(0.);
            state.present(&mut here, "F", HOLD_SECONDS);
            assert_eq!(here.hints.hold, Some(0.));
            assert_eq!(state.input(true, true, 0., HOLD_SECONDS), None);
            assert_eq!(
                state.input(false, true, HOLD_SECONDS * 0.9, HOLD_SECONDS),
                None
            );
            let mut away = resolve(std::f32::consts::PI);
            state.present(&mut away, "F", HOLD_SECONDS);
            assert!(away.target.is_none() && away.prompt.is_none());
            assert_eq!(state.input(false, true, HOLD_SECONDS, HOLD_SECONDS), None);
            state.present(&mut here, "F", HOLD_SECONDS);
            assert_eq!(here.hints.hold, Some(0.));
            assert_eq!(state.input(false, true, HOLD_SECONDS, HOLD_SECONDS), None);
        }
    }
}
