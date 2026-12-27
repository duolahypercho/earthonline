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
    let rcb_in = rt_iv_eval(p + n * .05).seal_sky > .5;
    if (rcb_in) { size = min(size, max(RCB_MOST, distance(p, lh_eye()) * LH_EYE)); }
    let key = lh_key(p, n, size, face.what, 0u);
";

/// The kernels that find a ray's cell (hit_cache.rs `find`). A ray's sample stays in its own cell:
/// only a ray its cell did not choose reads the cell of a point moved in the face, and only where
/// that cell holds light like its own (`ALIKE`).
pub(crate) fn find(s: &mut String) {
    if !on() || !s.contains("fn rt_iv_eval(") {
        return;
    }
    crate::rt_waves::swap(s, AT, TO);
    let from = s.find("fn lh_find(").expect("the cells' finder");
    let end = from + s[from..].find("\n}\n").expect("its end");
    s.insert_str(end, "\n    if (rcb_in && toward == 0u && atomicLoad(&lh_claims[slot]) != lh_rank(at)) {
        lh_slots[at] = rcb_read(rcb_moved(p, n, size, lh_ray(at)), n, size, face.what, slot);
    }");
    s.push_str(&format!(
        "
// (`--room-cell-blend`; room_cell_blend.rs)
const RCB_MOST: f32 = {MOST_M:?};
const RCB_ALIKE: f32 = {ALIKE:?};
// `p` moved in its face by up to half a cell each way, anew every frame.
fn rcb_moved(p: vec3f, n: vec3f, size: f32, ray: u32) -> vec3f {{
    let side = LH_LEAST * exp2(clamp(floor(log2(size / LH_LEAST)), 0., LH_LEVELS));
    let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(n.y) > .9);
    let a = normalize(cross(up, n));
    let b = cross(n, a);
    let h = rt_pcg(ray ^ (lh_frame() * 0x85ebca6bu));
    let u = vec2f(f32(h & 0xffffu), f32(h >> 16u)) / 65536. - .5;
    return p + (a * u.x + b * u.y) * side;
}}
// The cell at `at` if it is one of this face's facing, plane and material (the key's), already
// lit, and its light within a factor of `RCB_ALIKE` of the own cell's: a lamp's own cell, or a
// cell behind a thin wall, is not.
fn rcb_read(at: vec3f, n: vec3f, size: f32, what: u32, own: u32) -> u32 {{
    let key = lh_key(at, n, size, what, 0u);
    for (var i = 0u; i < LH_BUCKET; i++) {{
        let other = key.x + i;
        if (atomicLoad(&lh_tags[other]) != key.y) {{ continue; }}
        let seen = lh_cells[other].state & 255u;
        if (seen == 0u || seen >= LH_WATER || (lh_cells[own].state & 255u) == 0u) {{ return own; }}
        let ya = dot(lh_cells[own].light, vec3f(.2126, .7152, .0722));
        let yb = dot(lh_cells[other].light, vec3f(.2126, .7152, .0722));
        if (yb > RCB_ALIKE * ya || ya > RCB_ALIKE * yb) {{ return own; }}
        return other;
    }}
    return own;
}}
"
    ));
}

/// How unlike two cells' light may be and still be one surface's.
pub(crate) const ALIKE: f32 = 3.0;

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
        assert!(on.contains("lh_slots[at] = rcb_read(rcb_moved(p, n, size, lh_ray(at)), n, size, face.what, slot);"));
        assert!(on.contains("let key = lh_key(p, n, size, face.what, 0u);"), "a sample stays in its own cell");
    }

    /// A floor that runs on under a thin wall into a brighter room: the cell past the wall holds
    /// 40 times the light. No read takes it, and no sample is ever stored there.
    #[test]
    fn room_cell_blend_takes_nothing_from_a_bright_cell_behind_a_wall() {
        let cells = [1.0f32, 1.1, 40.0, 42.0];
        let read = |own: usize, moved: usize| {
            let (a, b) = (cells[own], cells[moved]);
            if b > ALIKE * a || a > ALIKE * b { a } else { b }
        };
        let mean: f32 = (0..64).map(|k| read(1, 1 + k % 2)).sum::<f32>() / 64.0;
        assert!((mean - 1.1).abs() < 1e-3, "{mean}");
        assert_eq!(read(2, 1), 40.0, "and the bright room none of the dim one");
        assert!((read(2, 3) - 42.0).abs() < 1e-3, "like cells still blend");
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
