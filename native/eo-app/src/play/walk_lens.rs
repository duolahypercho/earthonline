//! Local third-person framing and focus. Other cameras retain their own focus.
use super::{CameraView, Mode, Player, Renderer, flag_default};
use glam::DVec3;

#[derive(Clone, Copy, Debug)]
pub(super) struct WalkingLens {
    pub close: bool,
    focus: bool,
}

impl WalkingLens {
    pub fn from_args(raw: &[String], play_look: bool) -> Self {
        let close = flag_default(raw, "--close-camera", "--no-close-camera", play_look) && !raw.iter().any(|s| s == "--default-camera");
        Self { close, focus: flag_default(raw, "--player-focus", "--no-player-focus", close) }
    }

    fn target(self, player: &Player, view: &CameraView, following: bool) -> Option<f32> {
        if !self.focus || !following || !view.body_visible || player.mode != Mode::OnFoot {
            return None;
        }
        let shoulders = player.drawn_feet() + DVec3::Y * player.on_foot_cam.shoulder_height();
        // View depth, not distance to the off-axis shoulder. The camera already
        // eases the boom. Follow it directly so the player stays sharp on stops.
        let depth = (shoulders - view.eye).dot(view.forward);
        if !(1.0..=8.0).contains(&depth) {
            return None;
        }
        // Bias focus down the path by 0.05 dioptres. At the walking FOV that
        // costs <0.75 px at 1080p even at night, within the in-focus band.
        Some((depth.recip() - 0.05).recip() as f32)
    }

    pub fn apply_focus(self, renderer: &Renderer, player: &Player, view: &CameraView, following: bool) {
        if let Some(dof) = &renderer.dof {
            let enabled = renderer.look.options.sky.cine_camera && renderer.look.options.sky.dof;
            dof.set_focus_override(self.target(player, view, following && enabled));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::parse_full;
    use eo_player::camera::on_foot;

    #[test]
    fn walking_lens_follows_play_and_its_capture_without_changing_plain_benches() {
        for (flags, close, focus, oval) in [
            (&[][..], true, true, true),
            (&["--bench"], false, false, false),
            (&["--bench", "--play-look"], true, true, true),
            (&["--no-close-camera"], false, false, true),
            (&["--default-camera"], false, false, true),
            (&["--no-player-focus"], true, false, true),
            (&["--no-close-camera", "--player-focus"], false, true, true),
            (&["--no-close-camera", "--close-camera", "--no-player-focus", "--player-focus"], true, true, true),
            (&["--no-anamorphic"], true, true, false),
            (&["--bench", "--play-look", "--no-close-camera", "--no-anamorphic"], false, false, false),
        ] {
            let raw: Vec<String> = std::iter::once("--play").chain(flags.iter().copied()).map(str::to_owned).collect();
            let (args, opts, _) = parse_full(&raw).unwrap();
            assert_eq!((opts.walking_lens.close, opts.walking_lens.focus, args.look.anamorphic), (close, focus, oval), "{flags:?}");
        }
    }

    #[test]
    fn walking_lens_keeps_shoulders_in_focus_and_releases_other_views() {
        let lens = WalkingLens { close: true, focus: true };
        let mut player = Player::new(DVec3::ZERO, 0.0);
        let mut view = CameraView { eye: DVec3::new(-0.5, on_foot::PIVOT_HEIGHT, -2.15), forward: DVec3::Z, body_visible: true, fov_deg: 50.0, roll: 0.0 };
        for z in [2.15, 2.8, 3.45] {
            view.eye.z = -z;
            let focus = f64::from(lens.target(&player, &view, true).unwrap());
            assert!(focus > z && (z.recip() - focus.recip()) * 11.0 * 1.15 * 1.1 < 0.75);
            view.eye.x = -view.eye.x;
            assert_eq!(f64::from(lens.target(&player, &view, true).unwrap()), focus);
        }
        assert_eq!(lens.target(&player, &view, false), None);
        assert_eq!(WalkingLens { focus: false, ..lens }.target(&player, &view, true), None);
        assert_eq!(lens.target(&player, &CameraView { body_visible: false, ..view }, true), None);
        assert_eq!(lens.target(&player, &CameraView { forward: -DVec3::Z, ..view }, true), None);
        player.mode = Mode::Driving(0);
        assert_eq!(lens.target(&player, &view, true), None);
    }
}
