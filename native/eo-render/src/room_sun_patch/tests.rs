//! `--room-sun-patch` on the processor: a closed box with one window and the sun through it, the
//! same chances, light and weights as the shader's, against cosine rays alone; and its kernels.
use super::*;

type V = [f64; 3];
fn sub(a: V, b: V) -> V { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: V, b: V, k: f64) -> V { [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k] }
fn dot(a: V, b: V) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn unit(a: V) -> V { let l = dot(a, a).sqrt(); [a[0] / l, a[1] / l, a[2] / l] }

/// The room: across 4 m, up 2.7, back 5; the window in the front side (z = 0).
const SIZE: V = [4.0, 2.7, 5.0];
const WINDOW: [f64; 4] = [1.2, 2.6, 0.7, 2.0]; // x from, x to, y from, y to
/// Every face's own light besides the sun, so the taken share is tested with something left.
const REST: f64 = 0.05;
const ALBEDO: f64 = 0.6;

fn sun() -> V { unit([0.25, 0.6, -0.75]) }

/// Where a ray from inside leaves the box: how far, and the face's inward normal.
fn wall(o: V, d: V) -> (f64, V) {
    let mut best = (f64::MAX, [0.0; 3]);
    for k in 0..3 {
        if d[k].abs() > 1e-12 {
            let t = (if d[k] > 0.0 { SIZE[k] - o[k] } else { -o[k] }) / d[k];
            if t > 1e-9 && t < best.0 {
                let mut n = [0.0; 3];
                n[k] = if d[k] > 0.0 { -1.0 } else { 1.0 };
                best = (t, n);
            }
        }
    }
    best
}

/// Whether the sun reaches `x`: its ray leaves through the window.
fn sunlit(x: V) -> bool {
    let l = sun();
    let (t, n) = wall(x, l);
    let q = add(x, l, t);
    n == [0.0, 0.0, 1.0] && q[0] > WINDOW[0] && q[0] < WINDOW[1] && q[1] > WINDOW[2] && q[1] < WINDOW[3]
}

fn sun_part(x: V, nx: V) -> f64 {
    if sunlit(x) { ALBEDO * 3.0 * dot(nx, sun()).max(0.0) / std::f64::consts::PI } else { 0.0 }
}

/// `rsp_rect`: the declared opening span (here the window's) or the whole side, and the window band.
fn rect(declared: bool) -> [f64; 4] {
    let (a, b) = if declared { (WINDOW[0], WINDOW[1]) } else { (0.0, SIZE[0]) };
    [a, b, 0.4, 2.4]
}

/// `rsp_density` with the front side the one open side.
fn density(x: V, nx: V, r: [f64; 4]) -> f64 {
    let l = sun();
    let (t, _) = wall(x, l);
    let q = add(x, l, t);
    if !through_front(x) || q[0] < r[0] || q[0] > r[1] || q[1] < r[2] || q[1] > r[3] {
        return 0.0;
    }
    dot(nx, l).max(0.0) / ((-l[2]).abs() * (r[1] - r[0]) * (r[3] - r[2]))
}

/// `rsp_density`'s zero cases: the point's way to the sun leaves through the front side at all.
fn through_front(x: V) -> bool {
    wall(x, sun()).1 == [0.0, 0.0, 1.0]
}

fn chance_cosine(o: V, n: V, x: V, nx: V) -> f64 {
    let to = sub(x, o);
    let r2 = dot(to, to).max(0.01);
    let d = unit(to);
    dot(n, d).max(0.0) * (-dot(nx, d)).max(0.0) / (std::f64::consts::PI * r2)
}

fn rand(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// A cosine direction about the unit axis-aligned normal `n`.
fn cosine(n: V, s: &mut u64) -> V {
    let (r, a) = (rand(s).sqrt(), rand(s) * std::f64::consts::TAU);
    let (u, v) = if n[0] != 0.0 { ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]) } else if n[1] != 0.0 { ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]) } else { ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) };
    add(add([0.0; 3], u, r * a.cos()), add(v.map(|c| c * r * a.sin()), n, (1.0 - r * r).sqrt()), 1.0)
}

/// One cosine ray: what it reads.
fn plain(o: V, n: V, s: &mut u64) -> f64 {
    let d = cosine(n, s);
    let (t, nx) = wall(o, d);
    sun_part(add(o, d, t), nx) + REST
}

/// One sample with the switch: the cosine ray with its share taken off, and the patch through the side.
fn with_patch(o: V, n: V, r: [f64; 4], xi: [f64; 2], s: &mut u64) -> f64 {
    let d = cosine(n, s);
    let (t, nx) = wall(o, d);
    let x = add(o, d, t);
    let mut met = sun_part(x, nx) + REST;
    if sunlit(x) {
        let pa = density(x, nx, r);
        met -= sun_part(x, nx) * pa / (pa + chance_cosine(o, n, x, nx));
    }
    // a place in the side's rectangle, and the sunlight from it inward: through the window or the wall
    let q = [r[0] + xi[0] * (r[1] - r[0]), r[2] + xi[1] * (r[3] - r[2]), 0.0];
    if !(q[0] > WINDOW[0] && q[0] < WINDOW[1] && q[1] > WINDOW[2] && q[1] < WINDOW[3]) {
        return met.max(0.0);
    }
    let inward = sun().map(|c| -c);
    let (t, nx) = wall(add(q, inward, 1e-6), inward);
    let x = add(q, inward, t * 0.999999);
    let pa = density(x, nx, r);
    let pc = chance_cosine(o, n, x, nx);
    met.max(0.0) + if pa > 0.0 && pc > 0.0 { sun_part(x, nx) * pc / (pa + pc) } else { 0.0 }
}

fn stats(f: impl Fn(V, V, &mut u64) -> f64, o: V, n: V, sets: usize, each: usize) -> (f64, f64) {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let means: Vec<f64> = (0..sets).map(|_| (0..each).map(|_| f(o, n, &mut s)).sum::<f64>() / each as f64).collect();
    let mean = means.iter().sum::<f64>() / sets as f64;
    let spread = (means.iter().map(|m| (m - mean) * (m - mean)).sum::<f64>() / sets as f64).sqrt();
    (mean, spread)
}

/// Cells of `each` samples, the places in the rectangle as the shader takes them: the R2
/// sequence, shifted by the cell.
fn sequenced(o: V, n: V, r: [f64; 4], sets: usize, each: usize) -> (f64, f64) {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let means: Vec<f64> = (0..sets).map(|_| {
        let shift = [rand(&mut s), rand(&mut s)];
        (0..each as u32).map(|i| {
            let xi = [3242174889u32, 2447445414].map(|a| f64::from(i.wrapping_mul(a) >> 8) / 16777216.0);
            with_patch(o, n, r, [(shift[0] + xi[0]).fract(), (shift[1] + xi[1]).fract()], &mut s)
        }).sum::<f64>() / each as f64
    }).collect();
    let mean = means.iter().sum::<f64>() / sets as f64;
    (mean, (means.iter().map(|m| (m - mean) * (m - mean)).sum::<f64>() / sets as f64).sqrt())
}

#[test]
fn room_sun_patch_keeps_the_light_of_a_closed_box_and_narrows_its_spread() {
    // two side walls, the back wall and the ceiling
    let places: [(V, V); 4] = [([0.001, 1.4, 2.0], [1.0, 0.0, 0.0]), ([3.999, 0.8, 3.5], [-1.0, 0.0, 0.0]), ([2.0, 1.5, 4.999], [0.0, 0.0, -1.0]), ([1.5, 2.699, 2.5], [0.0, -1.0, 0.0])];
    for (o, n) in places {
        let (truth, _) = stats(plain, o, n, 1, 4_000_000);
        for declared in [false, true] {
            let r = rect(declared);
            let (mean, _) = sequenced(o, n, r, 1, 1_000_000);
            assert!((mean / truth - 1.0).abs() < 0.02, "at {o:?}: {mean} against {truth}");
            if !declared {
                continue;
            }
            // a cell of 120 samples; a sample with the switch is up to four rays, so the plain one
            // is given four times the rays
            let (_, was) = stats(plain, o, n, 600, 120 * 4);
            let (_, now) = sequenced(o, n, r, 600, 120);
            println!("at {o:?}: light {truth:.4} and {mean:.4}, spread {:.1} % and {:.1} % of it", 100.0 * was / truth, 100.0 * now / truth);
            assert!(was / now >= 3.0, "at {o:?}: spread {was} to {now}");
        }
    }
}

#[test]
fn room_sun_patch_is_off_until_named_and_fits_the_cells_kernel() {
    assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-sun"));
    let bounce = include_str!("../lumen/bounce_by_ray.wgsl");
    assert!(bounce.contains(HEAD) && bounce.contains(FACED), "the text the switch edits");
}
