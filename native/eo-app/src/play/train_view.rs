//! A camera on a running service. As with fly mode, the player remains at
//! their original location. Motion comes exclusively from the train feed.
use eo_player::input::{InputSettings, MOUSE_PITCH_RAD_PER_PX, MOUSE_YAW_RAD_PER_PX};
use eo_render::camera::Camera;
use glam::Vec3;
use winit::keyboard::KeyCode;

pub(super) const LINES: [&str; 8] = ["BART", "J", "K", "L", "M", "N", "T", "Caltrain"];
const VIEWS: [&str; 3] = ["on board", "follow", "platform"];
pub(super) const TOGGLE: KeyCode = KeyCode::KeyT;

pub(super) fn line(name: &str) -> anyhow::Result<usize> {
    LINES
        .iter()
        .position(|line| name.trim().eq_ignore_ascii_case(line))
        .ok_or_else(|| anyhow::anyhow!("train line must be one of {}", LINES.join(", ")))
}

#[derive(Default)]
pub(super) struct Ride {
    pub active: bool,
    trip: Option<i64>,
    line: usize,
    direction: u8,
    mode: u8,
    yaw: f64,
    pitch: f64,
}

impl Ride {
    pub fn new(requested: Option<usize>) -> Self {
        Self {
            active: requested.is_some(),
            line: requested.unwrap_or_default(),
            ..Default::default()
        }
    }

    pub fn title(&self) -> String {
        let line = LINES[self.line];
        let view = VIEWS[self.mode as usize];
        let end = eo_landmarks::trains::routes()
            .ok()
            .and_then(|routes| {
                routes
                    .iter()
                    .find(|r| r.line == line && r.direction == self.direction)
            })
            .and_then(|r| r.stops.last());
        if let Some(stop) = end {
            format!("{line} toward {} - {view}", stop.name)
        } else {
            format!("{line} - {view}")
        }
    }

    /// Only a camera cut needs to clear buffered look and player input.
    pub fn key(&mut self, code: KeyCode) -> bool {
        match code {
            TOGGLE => self.active = !self.active,
            KeyCode::Escape => self.active = false,
            KeyCode::KeyV => self.mode = (self.mode + 1) % VIEWS.len() as u8,
            KeyCode::KeyR => self.direction ^= 1,
            KeyCode::ArrowLeft => self.line = (self.line + LINES.len() - 1) % LINES.len(),
            KeyCode::ArrowRight => self.line = (self.line + 1) % LINES.len(),
            KeyCode::Home => (),
            _ => return false,
        }
        if !matches!(code, KeyCode::Home | KeyCode::KeyV) {
            self.trip = None;
        }
        self.yaw = 0.;
        self.pitch = 0.;
        true
    }

    pub fn pose(
        &mut self,
        network: &mut crate::trains::Network,
        time: f64,
    ) -> Option<(Vec3, Vec3)> {
        network.follow(
            LINES[self.line],
            self.direction,
            time,
            self.mode,
            &mut self.trip,
        )
    }

    pub fn camera(
        &mut self,
        (eye, direction): (Vec3, Vec3),
        mouse: [f64; 2],
        look: &InputSettings,
        aspect: f32,
        far: f32,
    ) -> Camera {
        let invert = if look.invert_y { -1. } else { 1. };
        let limit = crate::fly::PITCH_LIMIT;
        self.yaw = (self.yaw + mouse[0] * MOUSE_YAW_RAD_PER_PX * look.look_x)
            .rem_euclid(std::f64::consts::TAU);
        self.pitch = (self.pitch - mouse[1] * MOUSE_PITCH_RAD_PER_PX * look.look_y * invert)
            .clamp(-limit, limit);
        let dir = direction.normalize_or(Vec3::NEG_Z);
        let yaw = dir.x.atan2(-dir.z) + self.yaw as f32;
        let pitch =
            (dir.y.clamp(-1., 1.).asin() + self.pitch as f32).clamp(-limit as f32, limit as f32);
        Camera {
            near: 0.075,
            far,
            ..Camera::new(eye, yaw, pitch, aspect)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_platform_light_is_opt_in_and_respects_overrides() {
        let parse = |v: &[&str]| {
            super::super::parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>())
                .unwrap()
                .0
                .look
                .rail_lighting
        };
        // `--play` enables `--realtime-gi` (including `rail_lighting`); `--no-realtime-gi` keeps it off unless `--ride-train`.
        assert!(parse(&["--play"]));
        assert!(!parse(&["--play", "--no-realtime-gi"]));
        assert!(parse(&[
            "--play",
            "--no-realtime-gi",
            "--ride-train",
            "BART"
        ]));
        assert!(parse(&["--play", "--ride-train", "BART"]));
        assert!(!parse(&[
            "--play",
            "--no-rail-lighting",
            "--ride-train",
            "T"
        ]));
        assert!(parse(&[
            "--play",
            "--no-rail-lighting",
            "--rail-lighting",
            "--no-rail-riders"
        ]));
        // `--unified-gi` enables rail/platform lighting & hybrid reflections unless killed.
        let ugi = super::super::parse(&["--play", "--unified-gi"].map(str::to_owned))
            .unwrap()
            .0
            .look;
        assert!(ugi.rail_lighting && ugi.hybrid_reflect && ugi.radiance_cache);
        let ugi_killed = super::super::parse(
            &[
                "--play",
                "--unified-gi",
                "--no-train-platform-light",
                "--no-hybrid-reflect",
            ]
            .map(str::to_owned),
        )
        .unwrap()
        .0
        .look;
        assert!(
            !ugi_killed.rail_lighting && !ugi_killed.hybrid_reflect && ugi_killed.radiance_cache
        );
    }

    #[test]
    fn train_finish_can_be_isolated_without_changing_the_station_lights() {
        for (flags, enabled) in [
            (&[][..], true),
            (&["--no-rail-finish"], false),
            (&["--no-rail-finish", "--rail-finish"], true),
        ] {
            let args: Vec<_> = ["--play", "--ride-train", "N"]
                .into_iter()
                .chain(flags.iter().copied())
                .map(str::to_owned)
                .collect();
            let look = super::super::parse(&args).unwrap().0.look;
            assert!(look.rail_lighting);
            assert_eq!(look.rail_finish, enabled);
        }
    }

    #[test]
    fn ride_train_lens_respects_explicit_camera_and_lens_switches() {
        for (args, lens, active) in [
            (&["--play"][..], true, true),
            (&["--play", "--trains"], true, true),
            (&["--play", "--no-anamorphic"], false, false),
            (&["--play", "--ride-train", "BART"], true, true),
            (
                &["--play", "--no-anamorphic", "--ride-train", "N"],
                false,
                false,
            ),
            (
                &["--play", "--ride-train", "J", "--no-anamorphic"],
                false,
                false,
            ),
            (
                &[
                    "--play",
                    "--ride-train",
                    "L",
                    "--no-anamorphic",
                    "--anamorphic",
                ],
                true,
                true,
            ),
            (
                &["--play", "--ride-train", "T", "--no-cine-camera"],
                true,
                false,
            ),
        ] {
            let (a, _) =
                super::super::parse(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
                    .unwrap();
            let shaders = eo_render::look::ShaderFeatures::of(&a.look, false, false, false);
            assert_eq!(
                (a.look.anamorphic, shaders.anamorphic),
                (lens, active),
                "{args:?}"
            );
        }
    }

    #[test]
    fn ride_train_accepts_every_route_and_rejects_unavailable_modes() {
        let parse = |args: &[&str]| {
            super::super::parse(&args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>())
        };
        assert!(parse(&["--play"]).unwrap().1.ride_train.is_none());
        for flag in [
            "--no-agents",
            "--no-subway",
            "--no-trains",
            "--no-rail-walk",
            "--bench",
        ] {
            assert!(
                parse(&["--play", "--board-train", "BART", flag]).is_err(),
                "{flag}"
            );
        }
        for (index, line) in LINES.iter().enumerate() {
            let (_, o) = parse(&[
                "--play",
                "--board-train",
                line,
                "--rail-schedule",
                "20261202@09:00",
            ])
            .unwrap();
            assert_eq!(o.board_train, Some(index));
            assert!(o.ride_train.is_none() && o.rail_walk);
        }
        for (index, name) in LINES.iter().enumerate() {
            assert_eq!(
                parse(&["--play", "--ride-train", &name.to_ascii_lowercase()])
                    .unwrap()
                    .1
                    .ride_train,
                Some(index)
            );
        }
        for flag in ["--no-agents", "--no-trains", "--no-subway", "--bench"] {
            assert!(parse(&["--play", "--ride-train", "BART", flag]).is_err());
        }
        assert!(parse(&["--play", "--ride-train", "X"]).is_err());
        assert!(parse(&["--play", "--ride-train"]).is_err());
    }

    #[test]
    fn ride_train_toggle_is_free_on_foot_and_both_directions_are_scheduled() {
        let key_name = format!("{TOGGLE:?}");
        for action in eo_player::input::ALL_ACTIONS {
            assert!(
                !action.default_keys().contains(&key_name.as_str()),
                "conflict with {action:?}"
            );
        }
        let routes = eo_landmarks::trains::routes().unwrap();
        for line in LINES {
            for direction in [0, 1] {
                assert!(
                    routes
                        .iter()
                        .any(|r| r.line == line && r.direction == direction && !r.stops.is_empty()),
                    "{line} {direction}"
                );
            }
        }
    }

    #[test]
    fn ride_train_controls_preserve_the_car_and_reset_look_on_a_cut() {
        let mut ride = Ride::new(None);
        ride.key(TOGGLE);
        assert!(ride.active);
        ride.key(KeyCode::ArrowLeft);
        assert_eq!(LINES[ride.line], "Caltrain");
        ride.key(KeyCode::ArrowRight);
        ride.key(KeyCode::KeyR);
        let view = |r: &mut Ride, mouse| {
            r.camera(
                (Vec3::Y, Vec3::X),
                mouse,
                &InputSettings::default(),
                1.5,
                700.,
            )
        };
        let turned = view(&mut ride, [100., -60.]).forward();
        assert!(turned.y > 0.);
        assert!(!ride.key(KeyCode::KeyW));
        assert_eq!(view(&mut ride, [0., 0.]).forward(), turned);
        assert!(ride.key(KeyCode::Home));
        assert!((view(&mut ride, [0., 0.]).forward() - Vec3::X).length() < 1e-5);
        for mode in [1, 2, 0] {
            ride.key(KeyCode::KeyV);
            assert_eq!(ride.mode, mode);
            assert!((view(&mut ride, [0., 0.]).forward() - Vec3::X).length() < 1e-5);
            assert_eq!((ride.line, ride.direction), (0, 1));
        }
        ride.key(KeyCode::Escape);
        assert!(!ride.active);
    }
}
