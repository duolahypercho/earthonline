//! The sums of `--paint-weather` (landmarks_surface.wgsl `lm_paint_weather`) and
//! `--stucco-age` (cc0.wgsl `sa_stucco`) on the CPU: each is a brightness factor
//! whose mean must stay 1 while it varies as much as a photograph of a wall does.

#[cfg(test)]
mod tests {
    fn pcg(u: u32) -> u32 {
        let state = u.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
        (word >> 22) ^ word
    }
    fn hash(c: [f64; 3]) -> f64 {
        let [x, y, z] = c.map(|v| (v + 32768.0) as u32);
        pcg(x ^ pcg(y ^ pcg(z))) as f64 / 4_294_967_296.0
    }
    /// Value noise in [-1, 1] over unit cells (`lm_noise`; `sa_noise` with z 0).
    fn noise(p: [f64; 3]) -> f64 {
        let i = p.map(f64::floor);
        let u = [0, 1, 2].map(|k| { let f = p[k] - i[k]; f * f * (3.0 - 2.0 * f) });
        let at = |dx: f64, dy: f64, dz: f64| hash([i[0] + dx, i[1] + dy, i[2] + dz]);
        let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let x = |dy, dz| mix(at(0., dy, dz), at(1., dy, dz), u[0]);
        mix(mix(x(0., 0.), x(1., 0.), u[1]), mix(x(0., 1.), x(1., 1.), u[1]), u[2]) * 2.0 - 1.0
    }
    fn ss(a: f64, b: f64, x: f64) -> f64 {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
    fn stats(v: &[f64]) -> (f64, f64) {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        (mean, (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt() / mean)
    }

    /// Faces turned every way, a tower's height of them, near enough to resolve all.
    fn steel() -> Vec<f64> {
        let mut out = vec![];
        for face in 0..4 {
            let a = face as f64 * std::f64::consts::FRAC_PI_2;
            let n = [a.cos(), 0.0, a.sin()];
            for i in 0..90 {
                for j in 0..90 {
                    let (u, y) = (i as f64 * 0.43, 10.0 + j as f64 * 1.37);
                    let w = [-1500.0 + u * n[2].abs(), y, -3000.0 + u * n[0].abs()];
                    let big = noise([w[0] / 17.0, w[1] / 17.0, w[2] / 17.0]);
                    let mid = noise([w[0] / 3.5 + 5.0, w[1] / 6.0 + 9.0, w[2] / 3.5 + 2.0]);
                    let sun = (0.25 + 0.75 * (n[0] * -0.70 + n[2] * 0.71).max(0.0)).clamp(0.0, 1.0);
                    let fade = (sun * (0.7 + 0.9 * big + 0.7 * mid)).clamp(0.0, 1.0);
                    let fresh = if hash([(u / 4.0).floor(), (y / 6.0).floor(), 211.0]) < 0.16 { 1.0 } else { 0.0 };
                    let (lift, under) = ((y / 10.7).floor(), 10.7 * (-y / 10.7).rem_euclid(1.0));
                    let run = ss(0.05, 0.65, noise([u / 0.55, lift * 13.0, 141.0])) * (-under / 4.5).exp();
                    let (row, below) = ((y / 1.8).floor(), (y / 1.8).rem_euclid(1.0));
                    let seam = ss(0.25, 0.7, noise([u / 0.3, row * 7.0, 57.0])) * (1.0 - ss(0.0, 0.45, 1.0 - below));
                    let soot = (-(y - 67.0f64).abs() / 6.0).exp();
                    out.push((1.0 + 0.20 * big + 0.16 * mid) * (1.0 + 0.12 * fade) * (1.0 - 0.05 * fresh) * (1.0 - 0.42 * run) * (1.0 - 0.45 * seam) * (1.0 - 0.22 * soot) * 1.10);
                }
            }
        }
        out
    }

    fn stucco() -> Vec<f64> {
        let n2 = |x: f64, y: f64| noise([x, y, 0.0]);
        let mut out = vec![];
        for i in 0..400 {
            for j in 0..200 {
                let (u, y) = (i as f64 * 0.037, j as f64 * 0.033);
                let patching = 0.11 * n2(u / 1.4, y / 1.4) + 0.07 * n2(u / 0.35, y / 0.35);
                let dirt = (1.0 - ss(0.1, 0.9, y + 0.25 * n2(u / 0.5, 3.0))) * 0.28;
                let under = 3.15 * (-y / 3.15).rem_euclid(1.0);
                let run = ss(0.1, 0.7, n2(u / 0.16, (y / 3.15).floor() * 9.0)) * (-under / 0.9).exp() * 0.20;
                let ridge = n2(u / 0.7 + n2(u / 0.23, y / 0.23) * 0.4, y / 0.7 + 11.0).abs();
                let crack = (1.0 - ss(0.012, 0.0148, ridge)) * ss(0.15, 0.5, n2(u / 2.6 + 7.0, y / 2.6 + 1.0)) * 0.35;
                out.push((1.0 + patching) * (1.0 - dirt) * (1.0 - run) * (1.0 - crack) * 1.09);
            }
        }
        out
    }

    #[test]
    fn surface_age_keeps_the_mean_and_varies() {
        for (name, v, lo, hi) in [("steel", steel(), 0.10, 0.30), ("stucco", stucco(), 0.05, 0.20)] {
            let (mean, spread) = stats(&v);
            println!("{name}: mean {mean:.3} spread {spread:.3}");
            assert!((mean - 1.0).abs() < 0.05, "{name}: mean {mean}");
            assert!(spread > lo && spread < hi, "{name}: spread {spread}");
        }
    }

    /// A repainted plate is the same paint. Over 200 plates, each seen with and without
    /// its repaint, and with its own `--steel-plates` tone: no more than 8 % of lightness
    /// and 3 % of saturation between it and its neighbour.
    #[test]
    fn surface_age_repainted_plates_keep_their_hue() {
        let lum = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let sat = |c: [f64; 3]| 1.0 - c.iter().copied().fold(f64::MAX, f64::min) / c.iter().copied().fold(f64::MIN, f64::max);
        let c0 = [0.45, 0.075, 0.032];
        let paint = |fade: f64, fresh: f64, plate: f64| {
            let chalk = [1.75, 0.98, 0.82].map(|k| lum(c0) * k);
            let t = 0.55 * fade * (1.0 - 0.05 * fresh);
            let hue = [0, 1, 2].map(|i| c0[i] + (chalk[i] - c0[i]) * t);
            let v = (1.0 + 0.12 * fade) * (1.0 - 0.05 * fresh) * (1.0 + 0.06 * plate);
            hue.map(|h| h * lum(c0) / lum(hue) * v)
        };
        let (mut light, mut colour) = (0.0f64, 0.0f64);
        for i in 0..200 {
            let fade = hash([i as f64, 1.0, 5.0]);
            let plate = hash([i as f64, 2.0, 29.0]) - 0.5;
            let (a, b) = (paint(fade, 0.0, 0.0), paint(fade, 1.0, plate));
            light = light.max((lum(b) / lum(a) - 1.0).abs());
            colour = colour.max((sat(b) - sat(a)).abs());
        }
        assert!(light <= 0.08 && colour <= 0.03, "lightness {light}, saturation {colour}");
        let shader = include_str!("landmarks_surface.wgsl");
        assert!(!shader.contains("vec3<f32>(0.53, 0.037, 0.025)"), "a repaint's own hue is back");
    }
}
