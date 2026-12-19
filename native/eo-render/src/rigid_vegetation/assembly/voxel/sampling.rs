// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.

//! Offline nonseparable surface sampling. Cells, rays and reported axes use
//! Earth X/Y/Z, in metres with Y up. The direction sequence and eigensolver
//! operate in the source X/Z/Y order. Intersection and candidate collection
//! use an Earth CPU implementation. This is not a runtime paging policy.
use super::{Cell, Triangle};
use anyhow::{Result, ensure};
use std::collections::{BTreeMap, BTreeSet};

type V = [f32; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceVoxel {
    pub cell: Cell,
    pub source_triangle: u32,
    /// Barycentric weights of the first two source corners in UNORM16.
    pub barycentric: [u16; 2],
    pub coverage: f32,
    pub axis: V,
    pub axis_ratio: f32,
    /// The last hit remains available even if the fitted axes are ambiguous.
    pub hit_normal: V,
    /// Small principal minors relative to the trace indicate a planar sample.
    pub rank_one: bool,
    pub hits: u16,
    pub valid_rays: u16,
}

#[derive(Clone, Copy, Debug)]
struct Ray {
    origin: V,
    direction: V,
    length: f32,
}

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross([a, b, c]: V, [x, y, z]: V) -> V {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}

// Earth CPU substitute for the source ray scene. Both sides of a geometric
// leaf cast. Preserve hit depth to exclude occluders in the backup interval.
fn intersect(ray: Ray, triangle: &Triangle) -> Option<(f32, f32, f32)> {
    let [a, b, c] = triangle.positions;
    let e = sub(b, a);
    let f = sub(c, a);
    let h = cross(ray.direction, f);
    let det = dot(e, h);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let s = sub(ray.origin, a);
    let u = dot(s, h) / det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e);
    let v = dot(ray.direction, q) / det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(f, q) / det;
    ((0.0..=ray.length).contains(&t) && v.is_finite()).then_some((t, u, v))
}

fn quantize(u: f32, v: f32) -> [u16; 2] {
    let a = ((1.0 - u - v) * 65535.0).round() as u16;
    let b = (u * 65535.0).round() as u16;
    [a, b.min(65535 - a)]
}

fn weights([a, b]: [u16; 2]) -> V {
    // Preserve the original subtraction order for corners on bin boundaries.
    let [x, y] = [a, b].map(|w| f32::from(w) / 65535.);
    [x, y, 1. - x - y]
}

impl SurfaceVoxel {
    /// Source-order interpolation weights for the recorded attributes.
    pub fn weights(&self) -> [f32; 3] {
        weights(self.barycentric)
    }
}

fn dominant([a, b, c]: V) -> usize {
    // Max3Index uses strict comparisons. The last tied corner wins.
    if a > b && a > c {
        0
    } else if b > c {
        1
    } else {
        2
    }
}

fn normal(t: &Triangle, u: f32, v: f32) -> Option<V> {
    let [a, b, c] = t.normals;
    let n: V = std::array::from_fn(|i| a[i] * (1.0 - u - v) + u * b[i] + v * c[i]);
    let l = dot(n, n).sqrt();
    (l.is_finite() && l > 0.0).then(|| n.map(|x| x / l))
}

// Rays use unit-cell coordinates relative to the centre. Convert to metres
// once per cell, then intersect the same ray with all candidate faces.
#[cfg(test)]
fn sample_cell(
    triangles: &[Triangle],
    candidates: &[u32],
    p: [i32; 3],
    pitch: f32,
    rays: &[Ray],
    backup: f32,
) -> Result<Option<SurfaceVoxel>> {
    Ok(sample_hit(triangles, candidates, p, pitch, rays, backup)?.map(|(s, _)| s))
}

fn sample_hit(
    triangles: &[Triangle],
    candidates: &[u32],
    p: [i32; 3],
    pitch: f32,
    rays: &[Ray],
    backup: f32,
) -> Result<Option<(SurfaceVoxel, [f32; 3])>> {
    let center = p.map(|x| (x as f32 + 0.5) * pitch);
    let mut valid = rays.len();
    let mut hits = 0usize;
    let mut s = [[0.0f32; 3]; 3];
    let mut last = None;
    for r in rays {
        let ray = Ray {
            origin: std::array::from_fn(|k| {
                center[k] + pitch * r.origin[k] - backup * r.direction[k]
            }),
            direction: r.direction,
            length: pitch * r.length + backup,
        };
        let mut closest = None;
        let mut depth = f32::INFINITY;
        for &i in candidates {
            let tri = &triangles[i as usize];
            if let Some((t, u, v)) = intersect(ray, tri) {
                if t < depth {
                    depth = t;
                    closest = Some((tri, u, v));
                }
            }
        }
        if depth < backup {
            valid -= 1;
            continue;
        }
        let Some((tri, u, v)) = closest else {
            continue;
        };
        let Some(n) = normal(tri, u, v) else {
            anyhow::bail!("degenerate sampled foliage normal");
        };
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += n[i] * n[j];
            }
        }
        hits += 1;
        last = Some((tri, quantize(u, v), n, [1. - u - v, u, v]));
    }
    let Some((tri, barycentric, hit_normal, raw_weights)) = last else {
        return Ok(None);
    };
    ensure!(valid >= hits && hits > 0, "invalid voxel hit count");
    let s = s.map(|row| row.map(|x| x / valid as f32));
    let (axis, axis_ratio) = fit(s)?;
    let trace = s[0][0] + s[1][1] + s[2][2];
    let rank_one = [(0, 1), (0, 2), (1, 2)].iter().all(|&(a, b)| {
        (s[a][a] * s[b][b] - s[a][b] * s[a][b]).abs() <= 32. * f32::EPSILON * trace * trace
    });
    let v = SurfaceVoxel {
        cell: Cell {
            position: p,
            material: tri.material,
            bone: tri.joints[dominant(weights(barycentric))],
        },
        source_triangle: tri.source_triangle,
        barycentric,
        coverage: hits as f32 / valid as f32,
        axis,
        axis_ratio,
        hit_normal,
        rank_one,
        hits: u16::try_from(hits)?,
        valid_rays: u16::try_from(valid)?,
    };
    Ok(Some((v, raw_weights)))
}

///////////////////////////////////////////////////////////////////////////
//
// Copyright (c) 2002-2012, Industrial Light & Magic, a division of Lucas
// Digital Ltd. LLC
//
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
// *       Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
// *       Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
// *       Neither the name of Industrial Light & Magic nor the names of
// its contributors may be used to endorse or promote products derived
// from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
///////////////////////////////////////////////////////////////////////////

// Jacobi solver is modified version of code from ImathMatricAlgo.cpp
fn rotate([a, b]: [f32; 2], s: f32, tau: f32) -> [f32; 2] {
    [a - s * (b + tau * a), b + s * (a - tau * b)]
}

// MatrixUtil.h EigenSolver3, then the axially symmetric fit in SGGX.h.
// Preserve source column order when eigenvalues tie, including zero pairs.
fn fit(input: [[f32; 3]; 3]) -> Result<(V, f32)> {
    const TOL: f32 = 1.0e-8;
    const ORDER: [usize; 3] = [0, 2, 1];
    let mut a = ORDER.map(|i| ORDER.map(|j| input[i][j]));
    let mut basis = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut diag: V = std::array::from_fn(|i| a[i][i]);
    let off = |a: &[V; 3]| a[0][1].abs().max(a[0][2].abs()).max(a[1][2].abs());
    let eps = TOL * off(&a);
    if eps != 0.0 {
        for _ in 0..20 {
            let mut shift = [0.0f32; 3];
            let mut changed = false;
            for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
                let delta = a[j][j] - a[i][i];
                let y = a[i][j];
                a[i][j] = 0.0;
                a[j][i] = 0.0;
                if (2.0 * y).abs() <= TOL * delta.abs() {
                    continue;
                }
                let rho = delta / (2.0 * y);
                let sign = if rho < 0.0 { -1.0 } else { 1.0 };
                let t = sign / (rho.abs() + (1.0 + rho * rho).sqrt());
                let c = (1.0 + t * t).sqrt().recip();
                let s = c * t;
                let tau = s / (1.0 + c);
                let d = t * y;
                a[i][i] -= d;
                a[j][j] += d;
                shift[i] -= d;
                shift[j] += d;
                let [left, right] = rotate([a[i][k], a[j][k]], s, tau);
                a[i][k] = left;
                a[k][i] = left;
                a[j][k] = right;
                a[k][j] = right;
                for r in &mut basis {
                    let [x, y] = rotate([r[i], r[j]], s, tau);
                    r[i] = x;
                    r[j] = y;
                }
                changed = true;
            }
            for i in 0..3 {
                diag[i] += shift[i];
                a[i][i] = diag[i];
            }
            if !changed || off(&a) <= eps {
                break;
            }
        }
    }
    let sigma = diag.map(|v| v.abs().sqrt());
    let (mut score, mut pair) = (0.0f32, 0usize);
    for i in 0..3 {
        let x = sigma[i];
        let y = sigma[(i + 1) % 3];
        let cmp = x.min(y) / x.max(y);
        if cmp > score {
            score = cmp;
            pair = i;
        }
    }
    let axis = (pair + 2) % 3;
    let u = 0.5 * (sigma[pair] + sigma[(pair + 1) % 3]);
    let v = sigma[axis];
    ensure!(
        u.is_finite() && v.is_finite() && u.max(v) > 0.0,
        "empty foliage distribution"
    );
    let ratio = if u > v {
        1.0 - 0.5 * v / u
    } else {
        0.5 * u / v
    };
    Ok((ORDER.map(|i| basis[i][axis]), ratio))
}

fn evolve(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_add(2739110765);
    let h = seed.wrapping_mul(0x92955555);
    h ^ (h >> 15)
}
fn scramble(index: u32, seed: u32) -> u32 {
    let mut x = index.wrapping_add(seed);
    x ^= x.wrapping_mul(0x9c117646);
    x ^= x.wrapping_mul(0xe0705d72);
    x.reverse_bits()
}
fn sobol(index: u32, seed: &mut u32) -> [f32; 2] {
    let x = scramble(index, evolve(seed));
    let mut y = x ^ (x >> 16);
    for (mask, n) in [
        (0xff00ff00, 8),
        (0xf0f0f0f0, 4),
        (0xcccccccc, 2),
        (0xaaaaaaaa, 1),
    ] {
        y ^= (y & mask) >> n;
    }
    [x, y].map(|v| (scramble(v, evolve(seed)) >> 8) as f32 * (1.0 / 16777216.0))
}

// Match the source scalar approximation for Sobol angles in [0,2π).
// Across different libm implementations small changes can flip a slab test.
fn azimuth(v: f32) -> (f32, f32) {
    use std::f32::consts::{FRAC_1_PI, FRAC_PI_2, PI, TAU};
    let angle = TAU * v;
    let mut x = angle - TAU * ((FRAC_1_PI * 0.5) * angle + 0.5).trunc();
    let sign = if x > FRAC_PI_2 {
        x = PI - x;
        -1.
    } else if x < -FRAC_PI_2 {
        x = -PI - x;
        -1.
    } else {
        1.
    };
    let q = x * x;
    let sin = (((((-2.3889859e-8 * q + 2.7525562e-6) * q - 0.00019840874) * q + 0.008333331) * q
        - 0.16666667)
        * q
        + 1.)
        * x;
    let cos =
        ((((-2.6051615e-7 * q + 2.4760495e-5) * q - 0.0013888378) * q + 0.041666638) * q - 0.5) * q
            + 1.;
    (sin, sign * cos)
}
fn ray_for(index: u32, seed: &mut u32) -> Result<Ray> {
    // Bound retries for offline cooks. Each rejection advances the seed,
    // keeping the same sample index for the whole attempt sequence.
    for _ in 0..128 {
        let [u, v] = sobol(index, seed);
        let z = 1.0 - 2.0 * u;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let (sin, cos) = azimuth(v);
        let [x, y] = [r * cos, r * sin];
        let sign = if z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + z);
        let b = x * y * a;
        let tx = [1.0 + sign * a * (x * x), sign * b, -sign * x];
        let ty = [b, sign + a * (y * y), -y];
        let [u, v] = sobol(index, seed);
        let (sin, cos) = azimuth(v);
        let disk = [cos, sin].map(|v| u.sqrt() * v * (3.0f32.sqrt() * 0.5));
        let o: V = std::array::from_fn(|j| tx[j] * disk[0] + ty[j] * disk[1]);
        let d = [x, y, z];
        let mut near = f32::NEG_INFINITY;
        let mut far = f32::INFINITY;
        for j in 0..3 {
            if d[j] == 0.0 {
                if o[j].abs() > 0.5 {
                    far = f32::NEG_INFINITY;
                    break;
                }
                continue;
            }
            let inv = 1.0 / d[j];
            let center = -o[j] * inv;
            let extent = 0.5 * inv.abs();
            near = near.max(center - extent);
            far = far.min(center + extent);
        }
        if near < far {
            let point = |i: usize| o[i] + d[i] * near;
            return Ok(Ray {
                origin: [point(0), point(2), point(1)],
                direction: [x, z, y],
                length: far - near,
            });
        }
    }
    anyhow::bail!("no valid direction across voxel")
}

fn morton10([x, y, z]: [i32; 3]) -> u32 {
    let mut out = 0u32;
    for i in 0..10 {
        for (k, c) in [x, z, y].into_iter().enumerate() {
            out |= ((c as u32 >> i) & 1) << (i * 3 + k);
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub pitch_m: f32,
    /// One Morton-seeded ray or a request rounded up to complete 16-ray packets.
    pub rays: usize,
    /// Distance in cells by which multi-ray packet origins are pulled back.
    pub backup_cells: f32,
    /// Limit on indexed face references and seed-table entries for this cook.
    pub entry_budget: usize,
}

/// Opaque, nonseparable surface sampling with explicit coverage. The local
/// CPU gather conservatively inserts all cells in the triangle bounds, in
/// stable face order. It does not create geometry pages or a new renderer.
pub fn surfaces(triangles: &[Triangle], cfg: Sampling) -> Result<Vec<SurfaceVoxel>> {
    surfaces_with(triangles, cfg, |_, _| Ok(()))
}

/// Keep the same face and sampling order while forwarding precise barycentrics
/// to an optional material cook before reducing them to the source link.
pub(super) fn surfaces_with(
    triangles: &[Triangle],
    cfg: Sampling,
    mut visit: impl FnMut(&SurfaceVoxel, [f32; 3]) -> Result<()>,
) -> Result<Vec<SurfaceVoxel>> {
    let Sampling {
        pitch_m: pitch,
        rays,
        backup_cells,
        entry_budget,
    } = cfg;
    ensure!(
        pitch.is_normal()
            && pitch > 0.0
            && pitch <= f32::MAX / 524288.
            && backup_cells.is_finite()
            && backup_cells >= 0.0,
        "invalid voxel settings"
    );
    let backup = if rays == 1 { 0. } else { backup_cells * pitch };
    ensure!(
        backup.is_finite() && !triangles.is_empty() && triangles.len() <= u32::MAX as usize,
        "invalid voxel source"
    );
    // Match the source builder limit before rounding to complete packets.
    ensure!(rays > 0, "invalid sample count");
    let rays = rays.min(1024);
    let stride = if rays == 1 { 0 } else { rays.div_ceil(16) * 16 };
    let size = stride * 64;
    ensure!(
        size <= entry_budget && triangles.len() <= entry_budget - size,
        "voxel sampling budget exceeded"
    );
    let mut left = entry_budget - size;
    let mut grid = BTreeMap::<[i32; 3], Vec<u32>>::new();
    let mut active = Vec::new();
    let mut present = BTreeSet::new();
    for (i, t) in triangles.iter().enumerate() {
        ensure!(
            t.material < 64
                && t.positions
                    .iter()
                    .chain(&t.normals)
                    .flatten()
                    .all(|f| f.is_finite()),
            "invalid source surface"
        );
        let coord = |v: f32| -> Result<i32> {
            let n = (v / pitch).floor();
            ensure!(
                (-262144.0..=262143.0).contains(&n),
                "voxel grid coordinate outside anchor range"
            );
            Ok(n as i32)
        };
        let mut lo = [0; 3];
        let mut hi = [0; 3];
        let mut padded_lo = [0; 3];
        let mut padded_hi = [0; 3];
        for j in 0..3 {
            let [a, b, c] = t.positions.map(|p| p[j]);
            let low = a.min(b).min(c);
            let high = a.max(b).max(c);
            lo[j] = coord(low)?;
            hi[j] = coord(high)?;
            padded_lo[j] = coord(low - backup)?;
            padded_hi[j] = coord(high + backup)?;
        }
        let mut count = 1usize;
        for j in 0..3 {
            count = count
                .checked_mul((padded_hi[j] - padded_lo[j] + 1) as usize)
                .ok_or_else(|| anyhow::anyhow!("voxel grid extent overflow"))?;
        }
        ensure!(count <= left, "voxel candidate budget exceeded");
        left -= count;
        for z in padded_lo[2]..=padded_hi[2] {
            for y in padded_lo[1]..=padded_hi[1] {
                for x in padded_lo[0]..=padded_hi[0] {
                    let p = [x, y, z];
                    grid.entry(p).or_default().push(i as u32);
                    if (0..3).all(|j| p[j] >= lo[j] && p[j] <= hi[j]) && present.insert(p) {
                        active.push(p);
                    }
                }
            }
        }
    }
    let mut table = Vec::new();
    let entries = active.len().min(64) * stride;
    table.try_reserve_exact(entries)?;
    for i in 0..entries {
        table.push(ray_for((i as u32).reverse_bits(), &mut 0)?);
    }
    let mut out = Vec::new();
    for (i, p) in active.into_iter().enumerate() {
        let single;
        let sample = if rays == 1 {
            single = [ray_for(morton10(p).reverse_bits(), &mut 0)?];
            &single[..]
        } else {
            let start = (i & 63) * stride;
            &table[start..start + stride]
        };
        if let Some((v, weights)) = sample_hit(triangles, &grid[&p], p, pitch, sample, backup)? {
            visit(&v, weights)?;
            out.push(v);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(z: f32) -> Triangle {
        Triangle {
            positions: [[0., 0., z], [1., 0., z], [0., 1., z]],
            normals: [[0., 0., 1.]; 3],
            joints: [4, 7, 8],
            material: 1,
            vertices: [3, 4, 5],
            source_triangle: 42,
            prototype: None,
            source_blade: None,
        }
    }
    fn ray(u: f32, v: f32) -> Ray {
        Ray {
            origin: [u - 0.5, v - 0.5, -0.5],
            direction: [0., 0., 1.],
            length: 1.,
        }
    }
    fn close(v: V, e: V) {
        for (a, b) in v.into_iter().zip(e) {
            assert!((a - b).abs() < 2.0e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn source_sobol_retries_keep_the_index_and_advance_the_seed() -> Result<()> {
        let mut seed = 0;
        assert_eq!(sobol(0, &mut seed), [0.21420890, 0.18693578]);
        assert_eq!(seed, 3922364999);
        seed = 0;
        let r = ray_for(0, &mut seed)?;
        assert_eq!(seed, 2059353514); // third attempt
        close(r.origin, [0.5, -0.19401763, 0.08166062]);
        close(r.direction, [-0.93244886, -0.27785552, -0.23094454]);
        assert!((r.length - 1.0724449).abs() < 2.0e-6);
        seed = 0;
        let r = ray_for(1 << 31, &mut seed)?;
        assert_eq!(seed, 3549762702);
        close(r.origin, [0.36187419, -0.011662826, 0.5]);
        assert_eq!(morton10([1, 0, 0]), 1);
        assert_eq!(morton10([0, 1, 0]), 4);
        assert_eq!(morton10([0, 0, 1]), 2);
        assert_eq!(morton10([-1; 3]), (1 << 30) - 1);
        Ok(())
    }

    #[test]
    fn full_surface_moments_preserve_the_source_axis_order_on_ties() -> Result<()> {
        let up = [0., 1., 0.];
        for (diagonal, ratio) in [
            ([0., 1., 0.], 0.),
            ([1., 0., 0.], 1.),
            ([0., 0., 1.], 1.),
            ([1.; 3], 0.5),
        ] {
            let [x, y, z] = diagonal;
            assert_eq!(fit([[x, 0., 0.], [0., y, 0.], [0., 0., z]])?, (up, ratio));
        }
        let (axis, ratio) = fit([[0.62, 0.08, -0.12], [0.08, 0.21, 0.03], [-0.12, 0.03, 0.17]])?;
        close(axis, [0.9617404, 0.15556954, -0.22550745]);
        assert!((ratio - 0.5 * 0.4057663 / 0.8130671).abs() < 2.0e-6);
        assert!(fit([[0.; 3]; 3]).is_err());
        Ok(())
    }

    #[test]
    fn unequal_barycentrics_keep_source_identity_and_the_dominant_joint() -> Result<()> {
        let tri = plane(0.5);
        for (u, v, bone) in [(0.25, 0.125, 4), (0.625, 0.125, 7), (0.125, 0.625, 8)] {
            let hit = sample_cell(&[tri], &[0], [0; 3], 1., &[ray(u, v)], 0.)?.unwrap();
            assert_eq!(hit.cell.bone, bone);
            assert_eq!(hit.source_triangle, 42);
            assert_eq!(hit.hit_normal, [0., 0., 1.]);
            assert!(hit.rank_one);
            assert_eq!(hit.barycentric, quantize(u, v));
        }
        assert_eq!(quantize(0.25, 0.125), [40959, 16384]);
        assert_eq!(quantize(0., 0.), [65535, 0]);
        assert_eq!(quantize(1., 0.), [0, 65535]);
        assert_eq!(quantize(0., 1.), [0, 0]);
        assert_eq!(quantize(0.5, 0.), [32768, 32767]);
        for ([a, b], winner) in [([30000, 30000], 1), ([30000, 5535], 2), ([21845, 21845], 2)] {
            assert_eq!(dominant([a, b, 65535 - a - b].map(|v| v as f32)), winner);
        }
        // Computing the third weight by subtraction in f32 can break a
        // tie that still exists in the compact integer representation.
        assert_eq!(dominant(weights([21845, 21845])), 1);
        assert_eq!(dominant(weights([28000, 9535])), 0);
        assert_eq!(dominant(weights([1, 32767])), 2);
        assert_eq!(weights([21845, 21845])[2].to_bits(), 0x3eaaaaa9);
        Ok(())
    }

    #[test]
    fn occluder_in_backup_interval_is_removed_from_both_counts() -> Result<()> {
        let mut blocker = plane(-0.125);
        blocker.positions[1][0] = 0.4;
        blocker.positions[2][1] = 0.4;
        let faces = [blocker, plane(0.5)];
        let rays = [ray(0.125, 0.125), ray(0.625, 0.125), ray(0.9, 0.9)];
        let result = sample_cell(&faces, &[0, 1], [0; 3], 1., &rays, 0.25)?.unwrap();
        assert_eq!(
            (result.hits, result.valid_rays, result.coverage),
            (1, 2, 0.5)
        );
        assert_eq!(result.cell.bone, 7);
        assert!(sample_cell(&faces, &[0, 1], [0; 3], 1., &rays[2..], 0.)?.is_none());
        assert!(sample_cell(&faces, &[0, 1], [0; 3], 1., &rays[..1], 0.25)?.is_none());
        Ok(())
    }

    #[test]
    fn signed_grid_and_allocation_bounds_are_checked_before_sampling() -> Result<()> {
        let mut face = plane(-0.5);
        for p in &mut face.positions {
            p[0] -= 1.;
            p[1] -= 1.;
        }
        let config = Sampling {
            pitch_m: 1.,
            rays: 16,
            backup_cells: 0.,
            entry_budget: 2048,
        };
        let result = surfaces(&[face], config)?;
        assert!(
            result
                .iter()
                .any(|q| q.cell.position == [-1; 3] && q.hits > 0 && q.valid_rays == 16)
        );
        let rounded = surfaces(&[face], Sampling { rays: 2, ..config })?;
        assert_eq!(result, rounded);
        for cfg in [
            Sampling {
                pitch_m: 0.,
                ..config
            },
            Sampling {
                pitch_m: f32::NAN,
                ..config
            },
            Sampling {
                pitch_m: f32::MAX,
                ..config
            },
            Sampling { rays: 0, ..config },
            Sampling {
                backup_cells: -1.,
                ..config
            },
            Sampling {
                entry_budget: 1027,
                ..config
            },
            Sampling {
                rays: usize::MAX,
                ..config
            },
            Sampling {
                pitch_m: 1e-12,
                ..config
            },
        ] {
            assert!(surfaces(&[face], cfg).is_err());
        }
        face.normals[0][0] = f32::NAN;
        assert!(surfaces(&[face], config).is_err());
        Ok(())
    }
}
