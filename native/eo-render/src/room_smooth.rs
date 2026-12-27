//! `--room-smooth` (off; lab toggle `room_smooth`): a wall in a room gets one smooth light.
//!
//! A screen probe looks 64 ways every 16 px, and in a room most light comes through openings far
//! smaller than one way. What the history (lumen/jitter.rs, room_light_frames.rs) and the sharing
//! between probes (probe_filter.rs) leave of that noise is wider than the three passes of the
//! filter reach (some 28 px), so plain walls carried soft patches 40 to 150 px across, as strong
//! as a tenth of their light.
//!
//! With the switch the last filter pass takes, for a pixel in an interior volume, the mean of 81
//! places up to 4 steps of `STEP` half-resolution pixels each way, weighted by a gaussian two
//! steps wide. A place counts only on the pixel's own plane and facing its way, and less the
//! further its light is from the pixel's, so an edge, a corner and a strong shadow stay. No ray
//! and no pass more; outside the volumes the text of the pass is the same and the step unread.
//! Where much of the reach is other surfaces (under furniture, in a shelf, on a chair's rail) the
//! wide mean fades out: on the lab's off and on pictures it had lifted those shades.
//!
//! A surface with few frames behind it (the camera walking) takes a mean half as wide again, with
//! a looser likeness, so a probe's one bright ray (a lamp met by chance) does not stand as a disc.
//! From 48 frames on it is as above, so a still picture is the same.
//!
//! In a model on the lab's linear pictures of a closed dining room (8 half-resolution pixels a
//! step) the patches fall from 7.3 to 4.0 % on the back wall (the offline render of that room has
//! 1.9 to 2.6 %, the window's own outline), from 1.3 to 0.5 % and from 3.5 to 2.0 % on the sides.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-smooth", "--no-room-smooth"];
const TOGGLE: &str = "room_smooth";
const STEP: u32 = 8;
const MOST: u32 = 15;
/// Its place in `RtWaterParams::lamps[3]`, above room_light_frames.rs's frames.
const SHIFT: u32 = 20;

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
    crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
}

fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

/// The step between places, half-resolution pixels; 0: as without the switch.
pub fn step() -> u32 {
    if !built() {
        return 0;
    }
    crate::lab::toggle_u32(TOGGLE, if asked() { STEP } else { 0 }).min(MOST)
}

pub(crate) fn card_word() -> u32 {
    step() << SHIFT
}

const RESULT: &str = "    let r = select(c0, sum / wsum, wsum > 1e-6);\n";

/// The filter's source.
pub(crate) fn atrous(mut s: String) -> String {
    if !(built() && crate::look::shader_features().interior_volumes_active()) {
        return s;
    }
    swap(&mut s, RESULT, "    var r = select(c0, sum / wsum, wsum > 1e-6);\n    if (last) { r = rs_room(hp, g0, p0, r); }\n");
    s.push_str(&format!("
// (`--room-smooth`; room_smooth.rs) `g` the pixel's normal and depth, `p` it from the eye, `r`
// what the filter gave it.
fn rs_room(hp: vec2i, g: vec4f, p: vec3f, r: vec4f) -> vec4f {{
    var step = i32((u32(rt_water.lamps.w + .5) >> {SHIFT}u) & {MOST}u);
    if (step == 0 || !(rt_iv_eval(p + rt.cam.xyz).seal_sky > .5)) {{ return r; }}
    // a surface just come into view, or a room just entered, has few frames behind it: its mean is
    // half as wide again and asks less of the light's likeness, until the history holds 48 frames
    let young = 1. - smoothstep(8., 48., textureLoad(rt_in_c, hp, 0).x);
    step = min(step + i32(f32(step) * .5 * young), {MOST});
    let alike = mix(.6, 2., young);
    let sky = textureLoad(rt_in_sky, hp, 0).x;
    let own = rt_guide(r, sky);
    let plane = .01 + .004 * g.w;
    var sum = vec4f(0.);
    var wsum = 0.;
    // how much of the mean's reach is this pixel's own plane
    var own_plane = 0.;
    var reach = 0.;
    // and of the row and the column through the pixel: a stair's riser or tread is a strip, a small
    // share of the disc and the whole of one line
    var row = vec2f(0.);
    var column = vec2f(0.);
    for (var dy = -4; dy <= 4; dy++) {{
        for (var dx = -4; dx <= 4; dx++) {{
            let q = hp + vec2i(dx, dy) * step;
            let spread = exp(-f32(dx * dx + dy * dy) / 8.);
            reach += spread;
            if (any(q < vec2i(0)) || any(q >= vec2i(rt.size.xy))) {{ continue; }}
            let gq = textureLoad(rt_in_b, q, 0);
            if (gq.w < 0.) {{ continue; }}
            let c = textureLoad(rt_in_a, q, 0);
            let light = rt_guide(c, sky);
            let same = exp(-abs(dot(rt_ray_rel(q, gq.w) - p, g.xyz)) / plane) * pow(max(dot(g.xyz, gq.xyz), 0.), rt.fade.z);
            own_plane += spread * same;
            if (dy == 0) {{ row += vec2f(spread * same, spread); }}
            if (dx == 0) {{ column += vec2f(spread * same, spread); }}
            let w = spread * same * exp(-abs(light - own) / max(alike * max(own, light), 1e-4));
            sum += c * w;
            wsum += w;
        }}
    }}
    if (!(wsum > 1e-4)) {{ return r; }}
    // near furniture, in a niche or on a thin thing much of the reach is other surfaces: what the
    // three passes left stands there, with its contact shade
    let along = vec2f(row.x / max(row.y, 1e-4), column.x / max(column.y, 1e-4));
    let strip = smoothstep(.75, .95, max(along.x, along.y)) * (1. - smoothstep(.3, .55, min(along.x, along.y)));
    return mix(r, sum / wsum, max(smoothstep(.35, .85, own_plane / reach), strip));
}}
"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The share of the wide mean a pixel takes, as the shader has it: `own(dx, dy)` says whether
    /// that place lies on the pixel's plane.
    fn gate(own: &dyn Fn(i32, i32) -> bool) -> (f32, f32) {
        let smooth = |a: f32, b: f32, x: f32| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let (mut all, mut row, mut column) = ([0.0f32; 2], [0.0f32; 2], [0.0f32; 2]);
        for dy in -4..=4 {
            for dx in -4..=4 {
                let spread = (-((dx * dx + dy * dy) as f32) / 8.0).exp();
                let on = if own(dx, dy) { spread } else { 0.0 };
                for (sum, here) in [(&mut all, true), (&mut row, dy == 0), (&mut column, dx == 0)] {
                    if here {
                        sum[0] += on;
                        sum[1] += spread;
                    }
                }
            }
        }
        let (share, r, c) = (all[0] / all[1], row[0] / row[1], column[0] / column[1]);
        let disc = smooth(0.35, 0.85, share);
        (disc, disc.max(smooth(0.75, 0.95, r.max(c)) * (1.0 - smooth(0.3, 0.55, r.min(c)))))
    }

    /// A riser of 0.18 m at 4 m is some 15 half-resolution pixels high: one row of the places.
    #[test]
    fn room_smooth_reaches_along_a_stair_and_still_holds_back_under_furniture() {
        let riser = gate(&|_, dy| dy == 0);
        assert!(riser.0 == 0.0 && riser.1 > 0.95, "{riser:?}");
        let wall = gate(&|_, _| true);
        assert_eq!(wall, (1.0, 1.0));
        // a chair's rail or leg: neither line is whole
        let rail = gate(&|dx, dy| dx == 0 && dy == 0);
        assert!(rail.1 < 0.01, "{rail:?}");
        // a floor among legs: the lines are cut, so the disc's share decides as before
        let legs = gate(&|dx, dy| !(dx.rem_euclid(3) == 1 || dy.rem_euclid(4) == 2));
        assert!((legs.1 - legs.0).abs() < 1e-6, "{legs:?}");
        // the strip's noise: 9 places of one row in place of the pixel's own
        let weights: Vec<f32> = (-4..=4).map(|dx| (-((dx * dx) as f32) / 8.0).exp()).collect();
        let narrowed = weights.iter().map(|w| w * w).sum::<f32>().sqrt() / weights.iter().sum::<f32>();
        println!("a riser's wide mean: share {:.2} -> {:.2}; independent noise along it x {narrowed:.2}", riser.0, riser.1);
        assert!(narrowed < 0.5);
    }

    #[test]
    fn room_smooth_rides_above_the_frames_word_and_follows_the_last_switch() {
        assert_eq!((with(false, card_word), with(true, card_word)), (0, STEP << SHIFT));
        // the card reads the word from a float
        let word = (MOST << SHIFT) + ((1 << SHIFT) - 1);
        assert_eq!((word as f32 as u32, word >> SHIFT), (word, MOST));
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room"));
    }
}
