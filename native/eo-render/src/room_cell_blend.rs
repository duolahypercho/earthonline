//! `--room-cell-blend` (off; lab toggle `room_cell_blend`: 0 off, 1 as launched, else the largest
//! side of a cell in cm; follows `--interior-light`): in a room the hit cells are read blended, not
//! one block at a time.
//!
//! A hit cell's side grows with the ray's length (a quarter of it, up to a metre and more), and
//! every ray that ends in it takes its one mean: across a room the light under a lamp or on the
//! sun's patch came out in blocks, which the probes' rays then carried to the walls.
//!
//! With the switch each ray in a room looks up a point moved in the face by up to half a cell each
//! way, anew every frame. Over the frames a point then reads the cells round it, weighted by their
//! distance, as an interpolation does.
//!
//! The cells keep the ray's own size. A gathering ray stands for some 0.1 sr, a patch about a
//! third of its length wide, and the cell is what averages that patch: with cells of 0.25 m at the
//! end of an 8 m ray, a bright spot beside a lamp filled one ray's share of the floor or none, and
//! the station's floors came out in clouds. `MOST_M` only keeps a cell inside one room.
pub const SWITCHES: [&str; 2] = ["--room-cell-blend", "--no-room-cell-blend"];
const TOGGLE: &str = "room_cell_blend";
/// The largest side of a room's cell near the eye, as launched (hit_cache.wgsl `LH_LEAST` times 128).
pub const MOST_M: f32 = 4.0;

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
    most_cm() != 0
}

/// The largest side of a room's cell in the kernels built now, cm; 0 without the rule.
fn most_cm() -> u32 {
    const LAUNCHED: u32 = (MOST_M * 100.0) as u32;
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return if on { LAUNCHED } else { 0 };
    }
    let asked = crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    match crate::lab::toggle_u32(TOGGLE, u32::from(asked)) {
        1 => LAUNCHED,
        cm => cm.min(LAUNCHED),
    }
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
const RCB_MOST: f32 = {:?};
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
",
        f64::from(most_cm()) / 100.0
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

    /// A wall under a lamp that hangs 0.6 m off it, a ray of 4 m: its cells of a metre read one at
    /// a time, and read over 64 frames of moved points (as --room-light-frames holds).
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
            .map(|i| (0..64).map(|_| cell(at(i) + random() - 0.5, 1.0)).sum::<f64>() / 64.0)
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
        assert!(rms(&now) < rms(&was) && step(&now) < 0.3 * step(&was));
    }

    /// A floor under a ceiling with a lit spot of 0.3 m beside a lamp, 8 m of ray away: each probe
    /// has one ray for the patch. The spread between probes with cells of 0.25 m, and with the
    /// ray's own cells of 2 m.
    #[test]
    fn room_cell_blend_keeps_a_lit_spot_from_filling_one_probe_of_many() {
        let light = |x: f64, y: f64| if x.abs() < 0.15 && y.abs() < 0.15 { 100.0 } else { 1.0 };
        let cell = |x: f64, y: f64, side: f64| {
            let (lx, ly) = ((x / side).floor() * side, (y / side).floor() * side);
            let n = 64;
            (0..n * n).map(|i| light(lx + ((i % n) as f64 + 0.5) / n as f64 * side, ly + ((i / n) as f64 + 0.5) / n as f64 * side)).sum::<f64>() / (n * n) as f64
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut spread = |side: f64| {
            // 500 probes, each the mean of eight frames' rays into its patch of 2.8 m
            let probes: Vec<f64> = (0..500)
                .map(|_| (0..8).map(|_| {
                    let mut go = || (random() - 0.5) * 2.8 + (random() - 0.5) * side;
                    let (x, y) = (go(), go());
                    cell(x, y, side)
                }).sum::<f64>() / 8.0)
                .collect();
            let mean = probes.iter().sum::<f64>() / 500.0;
            ((probes.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / 500.0).sqrt() / mean, mean)
        };
        let ((small, a), (whole, b)) = (spread(0.25), spread(2.0));
        println!("probes' spread {small:.2} with cells of 0.25 m, {whole:.2} with the ray's; means {a:.2} {b:.2}");
        assert!(whole < 0.4 * small, "{whole} {small}");
        assert!(f64::from(MOST_M) >= 2.0);
    }
}
