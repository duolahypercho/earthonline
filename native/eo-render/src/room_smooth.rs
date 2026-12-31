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
//! At the viewport edge only visible taps count toward plane coverage. While a turn
//! reveals a surface, narrow the filter across a clipped axis and limit the advantage of
//! its older neighbours. Keep the full width along the edge so the noise still averages out.
//! Their samples never become the new pixel's temporal history.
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

const FOOTPRINT: &str = "
struct RsFootprint {
    falloff: vec2f,
    entry: f32,
    balance: f32,
}
fn rs_footprint(to_edge: vec2i, step: i32) -> RsFootprint {
    // At the edge of the view a one-sided mean pulls light from
    // further inside the frame. Shorten it only across that edge.
    let span = vec2f(to_edge) / f32(step);
    let taper = 1. - smoothstep(vec2f(0.), vec2f(4.), span);
    let falloff = vec2f(.125) + .45 * taper;
    let rim = max(taper.x, taper.y);
    let entry = 1. - smoothstep(3., 4., min(span.x, span.y));
    // Limit the pull of older, brighter samples on the visible side.
    // At the boundary an eight-frame tap weighs at most 1.45 times
    // a fresh one, before distance and geometry.
    return RsFootprint(falloff, entry, .65 * rim);
}
fn rs_room_offset(cell: vec2i, step: i32) -> vec2i {
    // A regular grid copies a newly exposed bright column every step.
    // Interleave three phases in each direction. Opposite taps balance,
    // the centre stays put, and no tap can leave the four-step footprint.
    let phase = vec2i((cell.y + 4) % 3 - 1, (4 - cell.x) % 3 - 1);
    let reach = vec2i(4 * step);
    return clamp(cell * step + phase * ((step + 1) / 3), -reach, reach);
}
";

/// The filter's source.
pub(crate) fn atrous(mut s: String) -> String {
    if !(built() && crate::look::shader_features().interior_volumes_active()) {
        return s;
    }
    swap(&mut s, RESULT, "    var r = select(c0, sum / wsum, wsum > 1e-6);\n    if (last) { r = rs_room(hp, g0, p0, r); }\n");
    s.push_str(FOOTPRINT);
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
    let dims = vec2i(rt.size.xy);
    let to_edge = min(hp, dims - 1 - hp);
    let footprint = rs_footprint(to_edge, step);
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
            let q = hp + rs_room_offset(vec2i(dx, dy), step);
            let delta2 = vec2f(f32(dx * dx), f32(dy * dy));
            var spread = exp(-dot(delta2, footprint.falloff));
            var confidence = 1.;
            if (footprint.entry > 0.) {{
                if (any(q < vec2i(0)) || any(q >= dims)) {{ continue; }}
                var age = 1.;
                if (young > 0.) {{ age = textureLoad(rt_in_c, q, 0).x; }}
                let weights = rt_room_tap(q, dims, step, footprint.entry * young, age);
                spread *= weights.x;
                confidence = mix(weights.y, 1., footprint.balance);
            }}
            reach += spread;
            let gq = textureLoad(rt_in_b, q, 0);
            if (gq.w < 0.) {{ continue; }}
            let c = textureLoad(rt_in_a, q, 0);
            let light = rt_guide(c, sky);
            let same = exp(-abs(dot(rt_ray_rel(q, gq.w) - p, g.xyz)) / plane) * pow(max(dot(g.xyz, gq.xyz), 0.), rt.fade.z);
            own_plane += spread * same;
            if (dy == 0) {{ row += vec2f(spread * same, spread); }}
            if (dx == 0) {{ column += vec2f(spread * same, spread); }}
            let w = spread * same * confidence * exp(-abs(light - own) / max(alike * max(own, light), 1e-4));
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
    fn a_turn_limits_light_borrowed_across_the_edge_but_keeps_the_tangent_on_gpu() {
        let source = crate::wgsl!("rt_gi.wgsl");
        let start = source.find("fn rt_room_tap(").unwrap();
        let end = start + source[start..].find("\n}").unwrap() + 2;
        let src = FOOTPRINT.to_owned() + &source[start..end] + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
// Sample a unit ramp on a flat wall. Only the first column is new.
fn ramp(h: vec2i) -> vec4f {
    let dims = vec2i(129);
    let f = rs_footprint(min(h, dims - h - 1), 8);
    var total = vec4f(0.);
    var sum = 0.;
    for (var y = -4; y <= 4; y++) {
        for (var x = -4; x <= 4; x++) {
            let delta = vec2i(x,y);
            let q = h + 8 * delta;
            if (any(q < vec2i(0)) || any(q >= dims)) { continue; }
            let d = vec2f(delta);
            let age = select(8., 1., q.x < 8 || q.x >= dims.x - 8);
            let t = rt_room_tap(q, dims, 8, f.entry, age);
            let w = exp(-dot(d*d, f.falloff)) * t.x * mix(t.y, 1., f.balance);
            total += w * vec4f(d, d*d);
            sum += w;
        }
    }
    return total / sum;
}
@compute @workgroup_size(1)
fn furnace() {
    let left = ramp(vec2i(4,64));
    let right = ramp(vec2i(124,64));
    let middle = ramp(vec2i(64));
    let top = ramp(vec2i(64,4));
    results[0] = vec4f(left.xy, right.xy);
    results[1] = vec4f(left.w, top.z, middle.z, top.y);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            return;
        };
        let [left, ly, right, ry, along, across, centre, top] = rows[0];
        // Less than one sample of bias. The old kernel shifted by about 1.8.
        assert!((0.0..1.0).contains(&left) && (left + right).abs() < 1e-4, "{:?}", rows[0]);
        assert!(ly.abs() + ry.abs() < 1e-4 && (0.0..1.0).contains(&top));
        assert!(centre > 3. && (along - centre).abs() + (across - centre).abs() < 1e-4);
    }

    #[test]
    fn a_flat_wall_keeps_coverage_at_the_viewport_boundary_on_gpu() {
        let source = crate::wgsl!("rt_gi.wgsl");
        let start = source.find("fn rt_room_tap(").unwrap();
        let end = start + source[start..].find("\n}").unwrap() + 2;
        let mut src = source[start..end].to_string();
        src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn coverage(h: vec2i, wall: bool) -> f32 {
    let dims = vec2i(128);
    var plane = 0.;
    var available = 0.;
    for (var y = -4; y <= 4; y++) {
        for (var x = -4; x <= 4; x++) {
            let q = h + vec2i(x,y) * 8;
            let tap = rt_room_tap(q, dims, 8, 1., 1.);
            let w = tap.x * exp(-f32(x*x + y*y) / 8.);
            available += w;
            if (wall || all(q == h)) { plane += w; }
        }
    }
    return smoothstep(.35, .85, plane / available);
}
@compute @workgroup_size(1)
fn furnace() {
    results[0] = vec4f(coverage(vec2i(64), true), coverage(vec2i(0,64), true),
        coverage(vec2i(127), true), coverage(vec2i(127), false));
    let dims = vec2i(128);
    let p = vec2i(16,64);
    let young = rt_room_tap(p, dims, 8, 1., 1.);
    let old = rt_room_tap(p, dims, 8, 1., 12.);
    let stable = rt_room_tap(p, dims, 8, 0., 1.);
    results[1] = vec4f(rt_room_tap(vec2i(-1,64), dims, 8, 1., 8.).x,
        young.x - old.x, select(0.,1.,young.y < old.y), stable.y);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            return;
        };
        assert_eq!(rows[0], [1., 1., 1., 0., 0., 0., 1., 1.]);
    }

    #[test]
    fn new_wall_samples_reject_a_periodic_band_on_both_axes_on_gpu() {
        // A sinusoid one tap apart is indistinguishable from constant light
        // on a regular grid. Measure both phases, including at the far edge.
        let src = FOOTPRINT.to_owned() + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn response(step: i32, flip: bool) -> vec4f {
    let edge = vec2i(step, 8 * step);
    let f = rs_footprint(select(edge, edge.yx, flip), step);
    var sum = vec4f(0.);
    for (var y = -4; y <= 4; y++) {
        for (var x = -4; x <= 4; x++) {
            let cell = vec2i(x, y);
            let offset = rs_room_offset(cell, step);
            if (any(abs(offset) > vec2i(4 * step)) || any(offset != -rs_room_offset(-cell, step))) {
                return vec4f(1.);
            }
            let d = select(offset.x, offset.y, flip);
            if (d > step) { continue; }
            let angle = 6.2831853 * f32(d) / f32(step);
            let weight = exp(-dot(vec2f(cell * cell), f.falloff));
            sum += weight * vec4f(cos(angle), sin(angle), 1., f32(d));
        }
    }
    return sum / sum.z;
}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let step = select(8, 12, id.x > 0u);
    results[2u * id.x] = response(step, false);
    results[2u * id.x + 1u] = response(step, true);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 1) else { return };
        for [a, b, gain, x, c, d, other_gain, y] in rows {
            assert!(a.hypot(b) < 0.3 && c.hypot(d) < 0.3, "band response {a} {b} {c} {d}");
            assert_eq!((gain, other_gain), (1., 1.));
            assert!((x - y).abs() < 1e-4, "asymmetric footprint {x} {y}");
        }
    }

    #[test]
    fn room_smooth_rides_above_the_frames_word_and_follows_the_last_switch() {
        assert_eq!((with(false, card_word), with(true, card_word)), (0, STEP << SHIFT));
        // the card reads the word from a float
        let word = (MOST << SHIFT) + ((1 << SHIFT) - 1);
        assert_eq!((word as f32 as u32, word >> SHIFT), (word, MOST));
        for name in SWITCHES {
            assert!(accepts(name));
            // A prefix alone must never enable room smoothing.
            for (end, _) in name.char_indices() {
                assert!(!accepts(&name[..end]));
            }
        }
    }
}
