//! `--room-light-frames` (off; lab toggle `room_light_frames`): surfaces in rooms average the
//! light the screen probes bring over more frames, and one bright frame no longer resets the average.
//!
//! A probe looks 64 ways a frame, and each way stands for a fifth of a steradian. In a room most
//! light comes through openings far smaller than that: a window seen through two doorways fills
//! a fifth of one way or less. A probe then meets it in one frame of many, and the probes of a
//! class look the same ways. The history kept 16 frames, and clamped them round the newest one:
//! a frame that met the window pulled the average most of the way up to it. So the wall carried
//! sharp-edged coloured patches that were other ones a second later.
//!
//! Worked out for one such wall (a bath's, which sees the front window through its door, the hall
//! and an opening; the window adds up to 19 cd/m2 to its 110): 16 frames clamped round the newest
//! are off by 3.7 cd/m2, at worst by 36; 64 frames so clamped by 3.3; 64 frames as here by 0.8, at
//! worst by 4. On a dining room's wall across from that window (54 of 164) it is 4.7 and 1.8. After
//! the light falls to 60 % the average is within 10 % of it in 43 to 54 frames, and within 5 % in 62
//! to 67 (9 and 19 as it was). A bound round the last 8 frames follows sooner, but there the dining
//! room's wall keeps faint bands (2.5).
//!
//! With the switch a surface in an interior volume keeps `KEEP` frames. Past the 16th each new
//! frame counts double, so what was gathered while the room was still finding its light fades. The
//! average is held to what the last `RECENT` frames say, within three of their standard errors,
//! not to the newest frame. It is stored rounded up or down by chance: an average this slow moves
//! by less than the texture's step. No ray more, no pass more.
//!
//! It keeps them at the edges of walls as well. The guard on the history (lumen/probe_visibility.wgsl)
//! gives a pixel's frames up when last frame's sample touched a pixel that shares no probe with it, which
//! a camera moved by a part of a pixel a frame does at every left and upper edge; the proof that saves them
//! (lumen/history_support.wgsl) knows placed models alone, and no wall. So the corner of a room carried a
//! ragged line, 5 % rough where the wall beside it was 0.4 %. In a room the frames stay where last frame's
//! sample lies on the pixel's own plane, one pixel away at most. Unchanged: every surface outside the
//! volumes, the short history near a changed lamp or thing, and the short one while the sun or sky
//! moves fast.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-light-frames", "--no-room-light-frames"];
/// (`--still-settle`, part of the base; lab toggle `still_settle`) While the view barely moves and
/// the sun holds, every surface keeps up to `MOST` frames, rooms and streets: a mean of 240 frames
/// moves a quarter as far from one frame to the next as one of 64. How far is read per point, as the
/// angle it moved in the view this frame: the turn of the view plus the eye's step over the point's
/// distance. Up to `TURN[0]` (a player who stands and breathes) it keeps `MOST`; by `TURN[1]`
/// (about a pixel of the half-size image) it is back to what it kept, 64 in a room.
pub const STILL_SWITCHES: [&str; 2] = ["--still-settle", "--no-still-settle"];
/// Radians a frame.
const TURN: [f32; 2] = [0.0002, 0.004];
/// What a street's surface eases down to while the view moves (the history's own limit is near it).
const OUT: u32 = 16;
/// The card's word for it, above every count of frames.
const SETTLE: u32 = 255;
const TOGGLE: &str = "room_light_frames";
const KEEP: u32 = 64;
const MOST: u32 = 240;
/// The frames whose mean and spread bound the average.
const RECENT: u32 = 12;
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
    crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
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
    let keep = frames();
    let settle = keep > 0 && built() && crate::lab::toggle_bool("still_settle", settles());
    (if settle { SETTLE } else { keep }) << SHIFT
}

/// Whether the switch is in force (the reflections' history lengthens with it).
pub fn still_settle() -> bool {
    built() && crate::lab::toggle_bool("still_settle", settles())
}

/// What `rlf_frames` gives a surface for a point that turned `turn` radians in the view.
#[cfg(test)]
fn settled(turn: f32, inside: bool) -> f32 {
    let base = if inside { KEEP } else { OUT } as f32;
    if turn >= TURN[1] {
        return if inside { base } else { 0.0 };
    }
    let t = ((turn - TURN[0]) / (TURN[1] - TURN[0])).clamp(0.0, 1.0);
    (MOST as f32 + (base - MOST as f32) * t * t * (3.0 - 2.0 * t)).floor()
}

fn settles() -> bool {
    crate::room_base::part(crate::rt_gi::process_args(), STILL_SWITCHES[0], STILL_SWITCHES[1])
}

const START: &str = "    var hist = vec4<f32>(0.0);\n    var mom = vec4<f32>(0.0);\n    if (rt.prev_cam.w > 0.5) {\n";
/// The history's limit, still and with the moving directions (lumen/jitter.rs).
const LIMITS: [&str; 2] = ["let limit = select(7., select(", "let limit = select(select(7., 15., rt.jitter.w > 0.), select("];
const COUNT: &str = "    let n = min(mom.x + 1.0, rt.params.w);\n";
const CLAMPS: [&str; 2] = ["hist = clamp(hist, max(mean - sigma * 2.75,", "hist = clamp(hist, max(mean - sigma_t * 2.75,"];
/// The guard that gives the frames up (rt_gi.wgsl, with `--lumen-probe-visibility`).
/// (Without that switch the line is a comment, with one space before `let`.)
const REUSE: &str = "    let lp_reuse = lp_history_supported(uv, lp_center, rt.size.zw);";
/// The mean over the neighbours that share a probe, and how many it takes.
const MEAN: &str = "                if (cnt >= 3.0) {\n";
const ENOUGH: &str = "if (cnt >= 6.) {";
const HELD: &str = "    textureStore(rt_out_a, hp, mix(hist, cur, 1.0 / n));\n";
const MOMENTS: &str = "mix(mom.yz, vec2<f32>(gs, gs * gs), 1.0 / n)";
/// `RtGiConfig::max_frames`: below it the sun or the sky is moving (rt_gi.rs `TemporalResponsiveness`).
const STILL: &str = "24.";

const MOMENTS_IN_ROOMS: &str = "mix(mom.yz, vec2<f32>(gs, gs * gs), 1.0 / select(n, min(n, RLF_RECENT), rlf > 0.))";

// A distant streamed block may subtend a large angle outside but cannot
// fill an enclosed receiver's hemisphere. Keep the long diffuse history
// beyond the room diagonal plus its fade. Never shorten a traced ray.
pub(crate) const EDIT_REACH: &str = "
fn rlf_edit_reach(ray: f32, seal: f32, diagonal: f32) -> f32 {
    return select(ray, min(ray, diagonal), seal > .5);
}
";

const SAME: &str = "
// (`--room-light-frames`) last frame's sample `q` lies on this pixel's own plane, one pixel away at most.
fn rlf_same(uv: vec2f, q: vec2i, c: vec3f, world: vec3f, g: vec4f) -> bool {
    if (!(rlf_frames(world) > 0.)) { return false; }
    let pg = textureLoad(rt_in_c, q, 0);
    if (!(pg.w > 0. && dot(pg.xyz, g.xyz) > .95 && all(abs(uv * vec2f(rt.size.zw) - .5 - 2. * vec2f(q)) < vec2f(1.5)))) { return false; }
    let away = rt.prev_cam.xyz - rt.cam.xyz + lp_history_ray(vec2u(q) * 2u, rt.size.zw, pg.w) - c;
    return abs(dot(away, g.xyz)) < .002 + .001 * g.w;
}
";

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
    swap(&mut s, limit, &format!("let limit = select(max({still}, rlf - 1.), select("));
    swap(&mut s, COUNT, "    let n = min(mom.x + select(1., .5, rlf > 0. && mom.x >= 16.), max(rt.params.w, rlf));\n");
    let clamp = CLAMPS.into_iter().find(|c| s.contains(c)).expect("the history's clamp");
    swap(&mut s, clamp, &format!("if (!(rlf > 0.)) {{ {clamp}"));
    if s.contains(REUSE) {
        swap(&mut s, REUSE, &REUSE.replace(';', " || rlf_same(uv, lp_center, c.xyz, world, g);"));
        s.push_str(SAME);
    }
    swap(&mut s, ENOUGH, "if (cnt >= 6. || rlf > 0.) {");
    swap(&mut s, "rt_changed_near(world, g.xyz, rt.fwd.w)", "edited_here");
    // (a pixel that shares its probes with hardly any other)
    swap(&mut s, MEAN, &format!("                rlf = rlf_frames(world);
                var reach = rt.fwd.w;
                if (rlf > 0. && rt_water.lights.w > 0.) {{
                    let room = rt_iv_eval(world + g.xyz * .01);
                    reach = rlf_edit_reach(reach, room.seal_sky, room.edit_reach);
                }}
                let edited_here = rt_changed_near(world, g.xyz, reach);
                if (cnt < 3. && rlf > 0. && edited_here) {{
                    mom.x = min(mom.x, select(3., 0., mom.y <= 1e-6));
                }}\n{MEAN}"));
    let from = s.find(&format!("{{ {clamp}")).unwrap();
    let end = from + s[from..].find(";\n").unwrap() + 1;
    s.insert_str(end, " }");
    swap(&mut s, HELD, &format!("    let recent = {MOMENTS_IN_ROOMS};
    textureStore(rt_out_a, hp, rlf_held(mix(hist, cur, 1.0 / n), recent, sky_luma, n, rlf, gid.xy));\n"));
    swap(&mut s, MOMENTS, "recent");
    let [from, to] = TURN;
    s.push_str(EDIT_REACH);
    s.push_str(&format!("
// (`--room-light-frames`; room_light_frames.rs)
fn rlf_frames(p: vec3f) -> f32 {{
    let keep = (u32(rt_water.lamps.w + .5) >> {SHIFT}u) & 255u;
    if (keep == 0u || rt.params.w < {STILL}) {{ return 0.; }}
    let settle = keep == {SETTLE}u;
    let inside = rt_iv_eval(p).seal_sky > .05;
    // (`--still-settle`) the angle the point moved in the view since last frame
    if (settle && rt.prev_cam.w > .5) {{
        let turn = length(rt.fwd.xyz - rt.prev_fwd.xyz) + length(rt.cam.xyz - rt.prev_cam.xyz) / max(length(p - rt.cam.xyz), .5);
        if (turn < {to:?}) {{ return floor(mix({MOST}., select({OUT}., {KEEP}., inside), smoothstep({from:?}, {to:?}, turn))); }}
    }}
    if (!inside) {{ return 0.; }}
    return f32(select(keep, {KEEP}u, settle));
}}
const RLF_RECENT: f32 = {RECENT}.;
// The average within three standard errors of the recent frames' mean, plus 1 %, and stored
// without a lean: the texture's step is a 1000th, more than a 64th of a small difference.
fn rlf_held(v: vec4f, recent: vec2f, sky_luma: f32, n: f32, keep: f32, px: vec2u) -> vec4f {{
    if (!(keep > 0.)) {{ return v; }}
    var held = v;
    if (n >= RLF_RECENT) {{
        let error = sqrt(max(0., recent.y - recent.x * recent.x) / (2. * RLF_RECENT - 1.));
        let room = 3. * error + .01 * recent.x;
        let g = rt_guide(v, sky_luma);
        held *= clamp(g, recent.x - room, recent.x + room) / max(g, 1e-6);
    }}
    let step = exp2(floor(log2(max(held, vec4f(6.2e-5)))) - 10.);
    return floor(held / step + rt_rand2(px, u32(rt.cam.w), 0x726cu).x) * step;
}}
"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A surface's average over frames of noisy light, as the history counts them: how far it
    /// moves from one frame to the next, at 64 frames and at `MOST`.
    #[test]
    fn still_settle_moves_a_quarter_as_far_each_frame() {
        let moved = |keep: u32| {
            let (mut held, mut n, mut most, mut seed) = (1.0f32, 0.0f32, 0.0f32, 7u32);
            for frame in 0..1200 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let now = (seed >> 16) as f32 / 32768.0; // mean 1
                n = (n + if n >= 16.0 { 0.5 } else { 1.0 }).min(keep as f32);
                let next = held + (now - held) / n;
                if frame >= 900 {
                    most = most.max((next - held).abs());
                }
                held = next;
            }
            most
        };
        let (as_before, still) = (moved(KEEP), moved(MOST));
        println!("largest step a frame: {:.2} % at {KEEP} frames, {:.2} % at {MOST}", 100.0 * as_before, 100.0 * still);
        assert!(still < 0.3 * as_before, "{still} {as_before}");
        assert!(MOST < SETTLE && SETTLE << SHIFT < 1 << 20, "the word stays clear of room_smooth.rs's");
    }

    /// Standing and breathing (5 mm a second, 3 m away, 60 frames a second) keeps every frame; a
    /// slow dolly (0.3 m/s) keeps more than a walk; a walk keeps what it kept before.
    #[test]
    fn still_settle_follows_how_far_the_point_moved() {
        let turn = |metres_a_second: f32| metres_a_second / 60.0 / 3.0;
        let [breath, dolly, walk] = [0.005, 0.3, 1.4].map(|v| settled(turn(v), true));
        println!("frames kept in a room: breathing {breath}, a slow dolly {dolly}, a walk {walk}");
        assert_eq!((breath, walk), (MOST as f32, KEEP as f32));
        assert!(dolly > walk && dolly < breath, "{dolly}");
        assert_eq!((settled(turn(1.4), false), settled(0.0, false)), (0.0, MOST as f32));
    }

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
