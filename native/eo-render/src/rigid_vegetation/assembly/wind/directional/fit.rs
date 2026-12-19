// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../../UPSTREAM.json for upstream files, changes and licence details.

//! Offline fit of area measured in square metres. Inputs are rounded to the
//! source direction precision before solving. Errors use the largest sample.
use std::f64::consts::SQRT_2;
type Matrix<const N: usize> = [[f64; N]; N];
type Quad = [f64; 6];
/// Tensor in xx, yy, zz, xy, xz, yz order, trace 3. Its scale is an area.
#[derive(Clone, Copy, Debug)]
pub struct AreaFit {
    pub shape: [f32; 6],
    pub scale_m2: f32,
    pub relative_rms: f32,
    pub max_relative_error: f32,
}
fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
// Column eigenvectors. Either design or tensor can be rank deficient on a single leaf.
fn eigen<const N: usize>(mut a: Matrix<N>) -> ([f64; N], Matrix<N>) {
    let mut v = [[0.0_f64; N]; N];
    for i in 0..N {
        v[i][i] = 1.0;
    }
    for _ in 0..32 * N * N {
        let (mut p, mut q, mut off, mut diag) = (0, 1, 0.0_f64, 0.0_f64);
        for i in 0..N {
            diag = diag.max(a[i][i].abs());
            for j in i + 1..N {
                if a[i][j].abs() > off {
                    (p, q, off) = (i, j, a[i][j].abs());
                }
            }
        }
        if off <= 1e-15 * diag.max(off) {
            break;
        }
        let (x, y, z) = (a[p][p], a[q][q], a[p][q]);
        let angle = 0.5 * (2.0 * z).atan2(y - x);
        let (s, c) = (angle.sin(), angle.cos());
        for i in 0..N {
            if i != p && i != q {
                let (u, w) = (a[i][p], a[i][q]);
                a[i][p] = c * u - s * w;
                a[p][i] = a[i][p];
                a[i][q] = s * u + c * w;
                a[q][i] = a[i][q];
            }
            let (u, w) = (v[i][p], v[i][q]);
            v[i][p] = c * u - s * w;
            v[i][q] = s * u + c * w;
        }
        a[p][p] = c * c * x - 2.0 * c * s * z + s * s * y;
        a[q][q] = s * s * x + 2.0 * c * s * z + c * c * y;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
    }
    (std::array::from_fn(|i| a[i][i]), v)
}
fn unit_form([x, y, z]: [f64; 3]) -> Quad {
    [
        x * x,
        y * y,
        z * z,
        SQRT_2 * x * y,
        SQRT_2 * x * z,
        SQRT_2 * y * z,
    ]
}
fn tensor([xx, yy, zz, xy, xz, yz]: Quad) -> Matrix<3> {
    [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
}
fn coefficients(mut q: Quad) -> Quad {
    for e in &mut q[3..] {
        *e /= SQRT_2;
    }
    q
}
fn seed(samples: &[(Quad, f64)]) -> Quad {
    let mut gram = [[0.0_f64; 6]; 6];
    let mut rhs = [0.0; 6];
    for &(b, a) in samples {
        for i in 0..6 {
            rhs[i] += b[i] * a * a;
            for j in 0..6 {
                gram[i][j] += b[i] * b[j];
            }
        }
    }
    let (lambda, v) = eigen(gram);
    let cutoff = lambda.into_iter().fold(0.0, f64::max) * 1e-12;
    let mut q = [0.0; 6];
    for k in 0..6 {
        if lambda[k] > cutoff {
            let axis = std::array::from_fn(|i| v[i][k]);
            let projection = dot(rhs, axis);
            for i in 0..6 {
                q[i] += axis[i] * projection / lambda[k];
            }
        }
    }
    q
}
fn project(input: Quad, samples: &[(Quad, f64)]) -> Quad {
    let (lambda, v) = eigen(tensor(coefficients(input)));
    let mut q = [0.0; 6];
    for k in 0..3 {
        for (out, (i, j)) in q
            .iter_mut()
            .zip([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)])
        {
            *out += lambda[k].max(0.0) * v[i][k] * v[j][k];
        }
    }
    for x in &mut q[3..] {
        *x *= SQRT_2;
    }
    let (mut top, mut bottom) = (0.0, 0.0);
    for &(b, a) in samples {
        let p = dot(b, q).max(0.0).sqrt();
        top += p * a;
        bottom += p * p;
    }
    if bottom > 0.0 {
        let factor = (top / bottom).powi(2);
        for x in &mut q {
            *x *= factor;
        }
    }
    q
}
fn objective(q: Quad, samples: &[(Quad, f64)]) -> (f64, Quad) {
    let (mut e, mut gradient) = (0.0, [0.0; 6]);
    let n = samples.len() as f64;
    for &(b, a) in samples {
        let p = dot(b, q).max(0.0).sqrt();
        e += (p - a).powi(2);
        let gain = (1.0 - a / p.max(1e-10)) / n;
        for i in 0..6 {
            gradient[i] += gain * b[i];
        }
    }
    (e / n, gradient)
}
pub fn fit(directions: &[[f64; 3]], area_m2: &[f64]) -> Option<AreaFit> {
    if directions.len() != area_m2.len() || area_m2.iter().any(|&a| !a.is_finite() || a < 0.0) {
        return None;
    }
    let peak = area_m2.iter().copied().fold(0.0, f64::max);
    if peak == 0.0 {
        return None;
    }
    let mut samples = Vec::with_capacity(directions.len());
    for (&d, &a) in directions.iter().zip(area_m2) {
        let d = d.map(|v| f64::from(v as f32));
        let n = dot(d, d).sqrt();
        if n == 0.0 || !n.is_finite() {
            return None;
        }
        samples.push((unit_form(d.map(|x| x / n)), a / peak));
    }
    let mut q = project(seed(&samples), &samples);
    let (mut e, mut g) = objective(q, &samples);
    'grad: for _ in 0..64 {
        if e <= 1e-20 {
            break;
        }
        let mut step = 1.0 / dot(g, g).sqrt().max(1.0);
        for _ in 0..24 {
            let candidate = project(std::array::from_fn(|i| q[i] - step * g[i]), &samples);
            let (new_e, new_g) = objective(candidate, &samples);
            if new_e.is_finite() && new_e < e - 1e-14 * e.max(1e-12) {
                (q, e, g) = (candidate, new_e, new_g);
                continue 'grad;
            }
            step *= 0.5;
        }
        break;
    }
    let m = (q[0] + q[1] + q[2]) / 3.0;
    if !m.is_finite() || m <= 0.0 {
        return None;
    }
    let scale = m.sqrt() * peak;
    if scale > f64::from(f32::MAX) || scale as f32 <= 0.0 {
        return None;
    }
    let mut shape = std::array::from_fn(|i| (q[i] / if i < 3 { m } else { SQRT_2 * m }) as f32);
    let as_quad = |s: [f32; 6]| {
        std::array::from_fn(|i| {
            if i < 3 {
                f64::from(s[i])
            } else {
                SQRT_2 * f64::from(s[i])
            }
        })
    };
    // Repair only the quantized tensor. Physical amplitude was fitted in f64.
    let minimum = eigen(tensor(coefficients(as_quad(shape))))
        .0
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    if minimum < 0.0 {
        let lift = (2e-7 - minimum) as f32;
        for v in &mut shape[..3] {
            *v += lift;
        }
        let r = 3.0 / (shape[0] + shape[1] + shape[2]);
        shape = shape.map(|v| r * v);
    }
    let scale_m2 = scale as f32;
    let mut error = 0.;
    let mut maximum = 0.0_f64;
    let quad = as_quad(shape);
    for &(b, a) in &samples {
        let v = (f64::from(scale_m2) / peak * dot(quad, b).max(0.).sqrt() - a).abs();
        error += v * v;
        maximum = maximum.max(v);
    }
    let relative_rms = (error / (samples.len() as f64)).sqrt() as f32;
    let max_relative_error = maximum as f32;
    (scale_m2.is_finite()
        && relative_rms.is_finite()
        && max_relative_error.is_finite()
        && shape.iter().all(|x| x.is_finite()))
    .then_some(AreaFit {
        shape,
        scale_m2,
        relative_rms,
        max_relative_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn isotropic_and_flat_measurements_preserve_projected_area() {
        let dirs = [
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 1., 0.],
            [0., 1., 1.],
            [1., 0., 1.],
        ];
        let iso = fit(&dirs, &[2.; 6]).unwrap();
        assert!((iso.scale_m2 - 2.).abs() < 1e-5 && iso.relative_rms < 1e-6);
        let flat = fit(&dirs, &[1., 0., 0., 0.5_f64.sqrt(), 0., 0.5_f64.sqrt()]).unwrap();
        assert!(flat.max_relative_error < 0.001);
        assert!((flat.shape[..3].iter().sum::<f32>() - 3.).abs() < 1e-6);
        let min = eigen(tensor(flat.shape.map(f64::from)))
            .0
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        assert!(min >= -1e-7);
    }
    #[test]
    fn invalid_inputs_are_rejected() {
        for value in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(fit(&[[1., 0., 0.]], &[value]).is_none());
        }
        assert!(fit(&[[0.; 3]], &[1.]).is_none());
        assert!(fit(&[[1., 0., 0.]], &[]).is_none());
        assert!(fit(&[], &[]).is_none());
    }
}
