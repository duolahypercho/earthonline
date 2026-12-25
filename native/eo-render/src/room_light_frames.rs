//! `--room-light-frames` (off; lab toggle `room_light_frames`): surfaces in rooms average the
//! light the screen probes bring over more frames.
//!
//! A probe looks 64 ways a frame, and each way stands for a fifth of a steradian. In a room most
//! light comes through openings far smaller than that: a window seen through two doorways fills
//! a fifth of one way or less. A probe then meets it in one frame of many, the probes of a class
//! look the same ways, and the history kept 16 frames: too few, so the wall carried sharp-edged
//! coloured patches that were other ones a second later. Worked out for one such
//! wall (a bath's, which sees the front window through its door, the hall and an opening): 16 frames
//! leave an error of 10 % of that light's peak, 32 leave 6 %, 64 leave 4 %.
//!
//! With the switch a surface in an interior volume keeps `KEEP` frames. Past the 16th each new
//! frame counts double, so what was gathered while the room was still finding its light fades. No
//! ray more, no pass more. Unchanged: every surface outside the volumes, the short history near a
//! changed lamp or thing, and the short one while the sun or sky moves fast. A light that
//! changes without telling (a person walking past the window) follows more slowly; the history's
//! clamp still bounds it.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-light-frames", "--no-room-light-frames"];
const TOGGLE: &str = "room_light_frames";
const KEEP: u32 = 64;
const MOST: u32 = 240;
/// Its place in `RtWaterParams::lamps[3]`, above room_bounce_mean.rs's samples and rays.
const SHIFT: u32 = 12;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) The switch for this thread alone, inside `body`.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.set(self.0);
        }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    crate::facade::last_switch(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
}

fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

/// The frames a room's surface keeps; 0: as without the switch.
pub fn frames() -> u32 {
    if !built() {
        return 0;
    }
    crate::lab::toggle_u32(TOGGLE, if asked() { KEEP } else { 0 }).min(MOST)
}

pub(crate) fn card_word() -> u32 {
    frames() << SHIFT
}

const START: &str = "    var hist = vec4<f32>(0.0);\n    var mom = vec4<f32>(0.0);\n    if (rt.prev_cam.w > 0.5) {\n";
/// The history's limit, still and with the moving directions (lumen/jitter.rs).
const LIMITS: [&str; 2] = ["let limit = select(7., select(", "let limit = select(select(7., 15., rt.jitter.w > 0.), select("];
const COUNT: &str = "    let n = min(mom.x + 1.0, rt.params.w);\n";
/// `RtGiConfig::max_frames`: below it the sun or the sky is moving (rt_gi.rs `TemporalResponsiveness`).
const STILL: &str = "24.";

/// The temporal stage's source.
pub(crate) fn temporal(mut s: String) -> String {
    let f = crate::look::shader_features();
    // (`surface_lighting` holds the limit)
    if !(built() && f.interior_volumes_active() && f.surface_lighting) {
        return s;
    }
    swap(&mut s, START, &START.replace("    if (", "    var rlf = 0.;\n    if ("));
    let limit = LIMITS.into_iter().find(|l| s.contains(l)).expect("the history's limit");
    let still = limit.strip_prefix("let limit = select(").and_then(|l| l.strip_suffix(", select(")).unwrap();
    swap(&mut s, limit, &format!("rlf = rlf_frames(world);\n                        let limit = select(max({still}, rlf - 1.), select("));
    swap(&mut s, COUNT, "    let n = min(mom.x + select(1., .5, rlf > 0. && mom.x >= 16.), max(rt.params.w, rlf));\n");
    s.push_str(&format!("
// (`--room-light-frames`; room_light_frames.rs)
fn rlf_frames(p: vec3f) -> f32 {{
    let keep = u32(rt_water.lamps.w + .5) >> {SHIFT}u;
    if (keep == 0u || rt.params.w < {STILL} || rt_iv_eval(p).seal_sky <= .05) {{ return 0.; }}
    return f32(keep);
}}
"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    // (the stage itself is validated in lumen/jitter_tests.rs)
    #[test]
    fn room_light_frames_ride_above_the_bounce_words_and_follow_the_last_switch() {
        assert_eq!((with(false, card_word), with(true, card_word)), (0, KEEP << SHIFT));
        let word = crate::room_bounce_mean::with(true, crate::room_bounce_mean::card_word) + (MOST << SHIFT);
        // the card reads the word from a float
        assert_eq!((word as f32 as u32, word >> SHIFT), (word, MOST));
        assert_eq!(word & ((1 << SHIFT) - 1), crate::room_bounce_mean::with(true, crate::room_bounce_mean::card_word));
        assert_eq!(STILL.parse::<f32>().unwrap(), crate::rt_gi::RtGiConfig::default().max_frames);
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-light"));
    }
}
