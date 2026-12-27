//! `--room-cell-blend` (off; lab toggle `room_cell_blend`; follows `--interior-light`): in a room,
//! the hit cells are small and read blended, not one block at a time.
//!
//! A hit cell's side grows with the ray's length (a quarter of it, up to a metre and more), and
//! every ray that ends in it takes its one mean: across a room the light under a lamp or on the
//! sun's patch came out in blocks, which the probes' rays then carried to the walls.
//!
//! With the switch a hit in a room has cells of at most `MOST_M` (or what the distance from the
//! eye asks, where that is more, so a long hall does not fill the table), and each ray looks up a
//! point moved in the face by up to half a cell each way, anew every frame. Over the frames a
//! point then reads the cells round it, weighted by their distance, as an interpolation does, and
//! each sample is shared the same way, so no light is gained or lost.
//!
//! The table holds 2,097,152 cells. A house of Beaver Street's or the stucco home's size has some
//! 900 m2 of faces, 15,000 cells at 0.25 m; in a hall the cap acts within 12.5 m of the eye.
pub const SWITCHES: [&str; 2] = ["--room-cell-blend", "--no-room-cell-blend"];
const TOGGLE: &str = "room_cell_blend";
/// The largest side of a room's cell near the eye (hit_cache.wgsl `LH_LEAST` times 8).
pub const MOST_M: f32 = 0.25;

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

/// Whether the kernels built now hold the rule.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let asked = crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    crate::lab::toggle_bool(TOGGLE, asked)
}

/// Where hit_cache.wgsl `lh_find` names a ray's cell.
const AT: &str = "    let size = max(max(t * LH_RAY, distance(p, lh_eye()) * LH_EYE), LH_RAY_LEAST);\n    let key = lh_key(p, n, size, face.what, 0u);\n";

const TO: &str = "    var size = max(max(t * LH_RAY, distance(p, lh_eye()) * LH_EYE), LH_RAY_LEAST);
    var looked = p;
    if (rt_iv_eval(p + n * .05).seal_sky > .5) {
        size = min(size, max(RCB_MOST, distance(p, lh_eye()) * LH_EYE));
        looked = rcb_moved(p, n, size, lh_ray(at));
    }
    let key = lh_key(looked, n, size, face.what, 0u);
";

/// The kernels that find a ray's cell (hit_cache.rs `find`).
pub(crate) fn find(s: &mut String) {
    if !on() || !s.contains("fn rt_iv_eval(") {
        return;
    }
    crate::rt_waves::swap(s, AT, TO);
    s.push_str(&format!(
        "
// (`--room-cell-blend`; room_cell_blend.rs) `p` moved in its face by up to half a cell each way.
const RCB_MOST: f32 = {MOST_M:?};
fn rcb_moved(p: vec3f, n: vec3f, size: f32, ray: u32) -> vec3f {{
    let side = LH_LEAST * exp2(clamp(floor(log2(size / LH_LEAST)), 0., LH_LEVELS));
    let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(n.y) > .9);
    let a = normalize(cross(up, n));
    let b = cross(n, a);
    let h = rt_pcg(ray ^ (lh_frame() * 0x85ebca6bu));
    let u = vec2f(f32(h & 0xffffu), f32(h >> 16u)) / 65536. - .5;
    return p + (a * u.x + b * u.y) * side;
}}
"
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_cell_blend_is_off_until_named_and_its_text_is_the_cells_own() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-cell"));
        let cells = crate::wgsl!("lumen/hit_cache.wgsl");
        assert_eq!(cells.matches(AT).count(), 1, "the lookup it replaces");
        let mut off = format!("fn rt_iv_eval(\n{cells}");
        with(false, || find(&mut off));
        assert!(!off.contains("rcb_moved"));
        let mut on = format!("fn rt_iv_eval(\n{cells}");
        with(true, || find(&mut on));
        assert!(on.contains("looked = rcb_moved(p, n, size, lh_ray(at));"));
    }

    /// A wall under a lamp that hangs 0.6 m off it, a ray of 4 m: the cells of a metre the
    /// launch has, read one at a time, and the cells of `MOST_M` read over 64 frames of moved points (as --room-light-frames holds).
    #[test]
    fn room_cell_blend_keeps_the_light_and_takes_the_blocks_away() {
        let light = |x: f64| 0.6f64.powi(3) / (x * x + 0.36).powf(1.5);
        let cell = |x: f64, side: f64| {
            let lo = (x / side).floor() * side;
            (0..200).map(|i| light(lo + (i as f64 + 0.5) / 200.0 * side)).sum::<f64>() / 200.0
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = 4000;
        let at = |i: usize| -4.0 + 8.0 * (i as f64 + 0.5) / n as f64;
        let was: Vec<f64> = (0..n).map(|i| cell(at(i), 1.0)).collect();
        let now: Vec<f64> = (0..n)
            .map(|i| (0..64).map(|_| cell(at(i) + (random() - 0.5) * f64::from(MOST_M), f64::from(MOST_M))).sum::<f64>() / 64.0)
            .collect();
        let truth: Vec<f64> = (0..n).map(|i| light(at(i))).collect();
        let sum = |v: &[f64]| v.iter().sum::<f64>();
        let rms = |v: &[f64]| (v.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64).sqrt() / (sum(&truth) / n as f64);
        // the largest step between two points 2 mm apart, in shares of the light under the lamp
        let step = |v: &[f64]| v.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max);
        println!(
            "cells on a wall under a lamp: mean {:.3} -> {:.3} of truth; error {:.1} % -> {:.1} %; largest step {:.1} % -> {:.1} %",
            sum(&was) / sum(&truth), sum(&now) / sum(&truth), 100.0 * rms(&was), 100.0 * rms(&now), 100.0 * step(&was), 100.0 * step(&now)
        );
        assert!((sum(&now) / sum(&truth) - 1.0).abs() < 0.03);
        assert!(rms(&now) < 0.25 * rms(&was) && step(&now) < 0.25 * step(&was));
    }
}
