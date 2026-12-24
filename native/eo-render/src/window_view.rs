//! (`--window-view`, off by default; `--no-window-view`) The street through a window, for an eye in a
//! room by day. A camera set for the room (`--indoor-meter`) has the sunlit street 6 to 8 stops over
//! middle grey, and the display's own shoulder is white from about 4, so the window is a white hole.
//! An eye does not see it so: it adapts to each part of the view apart. A photographer exposes the
//! window on its own; a game's camera gives its bright regions their own exposure.
//!
//! So do we: the regions over `KNEE_EV` keep a share of their stops, only as large as brings the
//! frame's brightest 1 % to `TOP_EV` (`kept`), while what is inside a region keeps its full contrast
//! (the camera's bilateral grid, cine_camera.wgsl). No light is added and none is moved: this is the
//! display, after the scene. Only `--hyper-tonemap` needs it; the other cameras have their own.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--window-view", "--no-window-view"];

/// Stops over middle grey up to which a region is as the meter leaves it: the room's own walls, lit
/// by the sky, stand under it.
pub const KNEE_EV: f64 = 1.0;
/// Where the brightest region goes. hyper_tonemap.rs puts a sunlit white wall outdoors here (+2.5 EV:
/// 231 of 255), so the street looks through the window as bright as it does in the street.
pub const TOP_EV: f64 = 2.5;
/// The least share of its stops a region keeps.
/// estimate: under a quarter the sky and the walls beneath it come out alike.
pub const LEAST: f64 = 0.25;

fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// `--window-view`, or a live A/B job's `window_view` (lab.rs).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("window_view", on)
}

/// The share of its stops over the knee that a region keeps in a frame whose brightest 1 % stands
/// `top_ev` over middle grey (cine_camera.wgsl, `k_high`).
pub fn kept(top_ev: f64) -> f64 {
    ((TOP_EV - KNEE_EV) / (top_ev - KNEE_EV).max(1e-3)).clamp(LEAST, 1.0)
}

/// The constants both of the camera's shaders read.
pub fn wgsl() -> String {
    format!("const WV_KNEE_EV: f32 = {KNEE_EV:?};\nconst WV_TOP_EV: f32 = {TOP_EV:?};\nconst WV_LEAST: f32 = {LEAST:?};\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--window-view"]) && !a(&["--window-view", "--no-window-view"]));
    }

    /// A street 6 stops over the room lands where a sunlit wall does outdoors, short of white; a frame
    /// without a bright window is left alone, and a brighter region stays the brighter one.
    #[test]
    fn a_window_keeps_its_street() {
        let day = 1.0;
        let shown = |ev: f64, top: f64| {
            let out = KNEE_EV.min(ev) + (ev - KNEE_EV).max(0.0) * kept(top);
            crate::hyper_tonemap::curve_1d(0.18 * out.exp2(), day)
        };
        let plain = |ev: f64| crate::hyper_tonemap::curve_1d(0.18 * ev.exp2(), day);
        assert_eq!(kept(2.0), 1.0);
        assert!(plain(6.0) > 0.97, "white without it: {}", plain(6.0));
        assert!((0.55..0.88).contains(&shown(6.0, 7.0)), "{}", shown(6.0, 7.0));
        assert!(shown(7.0, 7.0) > shown(5.0, 7.0) + 0.05, "sky over wall: {} {}", shown(7.0, 7.0), shown(5.0, 7.0));
        assert_eq!(shown(0.5, 7.0), plain(0.5), "the room as it was");
    }

    /// Both shaders carry it, and the uniform's word is out of the way without it.
    #[test]
    fn the_camera_reads_it_in_a_room_by_day_only() {
        let mut u = crate::cine_post::CineUniform::new();
        for (share, sun, hyper) in [(0.0, 40.0, true), (1.0, -20.0, true), (1.0, 40.0, false)] {
            u.apply_window_view(share, sun, hyper);
            assert!(u.cam7[1] <= 1.0, "{share} {sun} {hyper}");
        }
        u.apply_window_view(1.0, 40.0, true);
        assert!((u.cam7[1] - 2.0).abs() < 1e-3);
        assert!(crate::wgsl!("hyper_tonemap.wgsl").contains("cine.cam7.y - 1.0") && crate::wgsl!("cine_camera.wgsl").contains("cine.cam7.y - 1.0"));
    }
}
