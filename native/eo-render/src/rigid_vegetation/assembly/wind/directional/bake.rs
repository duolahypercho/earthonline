// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../../UPSTREAM.json for upstream files, changes and licence details.

//! Offline, whole-rig directional bake for the checked five wood roles and
//! double-sided, single-sheet blade role. Units are metres, seconds and m².
//! The assembly iterator supplies the activated transforms. The digest also
//! covers the unquantized records, parent links, tip frame and source manifest.
use super::basis;
use super::fit::{self, AreaFit};
use crate::rigid_vegetation::{assembly::voxel::for_each_triangle, source::VerifiedFig};
use anyhow::{Result, ensure};
use glam::DVec3 as V;
use sha2::{Digest, Sha256};

const DIRS: usize = 64;
const SIDE: usize = 96;
const AREA_MIN: f64 = 1.0e-8; // 1e-4 cm²
const RAY_EPSILON: f64 = 1.0e-12; // 1e-8 cm²
const MERGE_M: f64 = 1.0e-5;
const WOOD_TAU: f64 = 8.0;
const BLADE_TAU: f64 = 0.4;
#[derive(Clone, Copy, Debug)]
struct Face {
    p: V,
    u: V,
    v: V,
    area: V,
    owner: usize,
    instance: u32,
    wood: bool,
}
#[derive(Clone, Copy, Debug)]
struct Bounds {
    lo: V,
    hi: V,
}
impl Bounds {
    fn add(&mut self, p: V) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
    }
    fn corners(&self) -> impl Iterator<Item = V> + '_ {
        (0..8).map(|i| {
            V::new(
                if i & 1 == 0 { self.lo.x } else { self.hi.x },
                if i & 2 == 0 { self.lo.y } else { self.hi.y },
                if i & 4 == 0 { self.lo.z } else { self.hi.z },
            )
        })
    }
}
#[derive(Debug, Default)]
pub struct Coverage {
    pub by_role: [u32; 6],
    pub ambiguous: u32,
    pub degenerate: u32,
    pub mixed: u32,
    pub active_instances: u32,
}
struct Geometry {
    faces: Vec<Face>,
    bounds: Vec<Bounds>,
    coverage: Coverage,
    revision: [u8; 32],
}
fn majority([a, b, c]: [u16; 3]) -> Option<usize> {
    if a == b || a == c {
        Some(a as usize)
    } else if b == c {
        Some(b as usize)
    } else {
        None
    }
}
fn geometry(fig: &VerifiedFig, tips: &[[f64; 3]], manifest: [u8; 32]) -> Result<Geometry> {
    let mut faces = Vec::new();
    let mut bounds = vec![
        Bounds {
            lo: V::splat(f64::INFINITY),
            hi: V::splat(f64::NEG_INFINITY)
        };
        1 + fig.instances.len()
    ];
    let mut coverage = Coverage::default();
    let mut h = Sha256::new();
    h.update(b"EO/fig/wind/v1/wood=0,1,2,3,4/blade=5/single-sheet-double-sided/ue-xyz/m");
    h.update(manifest);
    h.update(fig.rig_digest);
    h.update([DIRS as u8, SIDE as u8]);
    for x in [AREA_MIN, RAY_EPSILON, MERGE_M, WOOD_TAU, BLADE_TAU] {
        h.update(x.to_le_bytes());
    }
    for (t, j) in tips.iter().zip(&fig.joints) {
        h.update((j.parent.map_or(u32::MAX, |p| p as u32)).to_le_bytes());
        for v in t {
            h.update(v.to_le_bytes());
        }
        for v in j.pivot.into_iter().chain([j.angle_limit_rad]) {
            h.update(v.to_le_bytes());
        }
    }
    for id in &fig.prototypes {
        h.update(id.to_le_bytes());
    }
    for i in &fig.instances {
        for a in [i.source_blade, i.joint, i.prototype] {
            h.update(a.to_le_bytes());
        }
        for v in i.local.into_iter().flatten() {
            h.update(v.to_le_bytes());
        }
    }
    for_each_triangle(fig, |t| {
        ensure!(
            t.material < 6 && (t.material == 5) == t.source_blade.is_some(),
            "unknown surface role"
        );
        for id in [
            t.source_triangle,
            t.prototype.unwrap_or(u32::MAX),
            t.source_blade.unwrap_or(u32::MAX),
            t.material,
        ]
        .into_iter()
        .chain(t.vertices)
        {
            h.update(id.to_le_bytes());
        }
        for j in t.joints {
            ensure!((j as usize) < fig.joints.len(), "invalid wind face joint");
            h.update(j.to_le_bytes());
        }
        for v in t.positions.into_iter().flatten() {
            ensure!(v.is_finite(), "invalid wind vertex");
            h.update(v.to_le_bytes());
        }
        coverage.by_role[t.material as usize] += 1;
        if t.joints != [t.joints[0]; 3] {
            coverage.mixed += 1;
        }
        let Some(owner) = majority(t.joints) else {
            coverage.ambiguous += 1;
            return Ok(());
        };
        let instance = match t.source_blade {
            Some(i) => {
                ensure!((i as usize) < fig.instances.len(), "unknown blade");
                let leaf = fig.instances[i as usize];
                ensure!(
                    leaf.source_blade == i
                        && leaf.joint as usize == owner
                        && t.joints == [owner as u16; 3],
                    "misassigned wind blade"
                );
                i + 1
            }
            None => 0,
        };
        // Convert Y-up into Z-up, reversing winding once.
        let [p, q, r] = t
            .positions
            .map(|[x, y, z]| V::new(x.into(), z.into(), y.into()));
        let (u, v) = (r - p, q - p);
        let area = u.cross(v) * 0.5;
        if area.length_squared() == 0.0 {
            coverage.degenerate += 1;
            return Ok(());
        }
        for point in [p, q, r] {
            bounds[instance as usize].add(point);
        }
        faces.push(Face {
            p,
            u,
            v,
            area,
            owner,
            instance,
            wood: t.material < 5,
        });
        Ok(())
    })?;
    ensure!(
        !faces.is_empty() && bounds.iter().all(|b| b.lo.is_finite() && b.hi.is_finite()),
        "missing wind face role or blade"
    );
    coverage.active_instances = (bounds.len() - 1) as u32;
    Ok(Geometry {
        faces,
        bounds,
        coverage,
        revision: h.finalize().into(),
    })
}
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
    t: f64,
    instance: u32,
    owner: usize,
    wood: bool,
    front: bool,
}
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Measure {
    geometric: f64,
    unshielded: f64,
    intercepted: f64,
}
impl Measure {
    fn add(&mut self, x: Self) {
        self.geometric += x.geometric;
        self.unshielded += x.unshielded;
        self.intercepted += x.intercepted;
    }
}
fn composite(ray: &mut [Hit], area: f64, out: &mut [Measure]) {
    ray.sort_unstable_by(|a, b| {
        a.t.total_cmp(&b.t)
            .then(a.instance.cmp(&b.instance))
            .then(a.owner.cmp(&b.owner))
            .then(a.wood.cmp(&b.wood))
    });
    let mut pass = 1.0_f64;
    let mut i = 0;
    while i < ray.len() {
        let f = ray[i];
        let mut sides = [0.0_f64; 2];
        while i < ray.len() {
            let h = ray[i];
            if h.t - f.t >= MERGE_M
                || h.instance != f.instance
                || h.owner != f.owner
                || h.wood != f.wood
                || (h.wood && h.front != f.front)
            {
                break;
            }
            sides[usize::from(h.front)] = 1.0;
            i += 1;
        }
        let w = area * (sides[0] + sides[1]);
        out[f.owner].unshielded += w;
        out[f.owner].intercepted += pass * w;
        pass *= if f.wood {
            (-WOOD_TAU).exp()
        } else {
            (-BLADE_TAU).exp()
        };
    }
}
fn direction(k: usize) -> V {
    let z = 1.0f32 - 2.0 * (k as f32 + 0.5) / DIRS as f32;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let p = k as f32 * (std::f32::consts::TAU * (1.0 - 1.0 / 1.6180339887498949_f32));
    V::new((r * p.cos()) as f64, (r * p.sin()) as f64, z.into())
}

/// The optional exhaustive loop uses identical two-sided, closed barycentric tests.
/// Both paths retain all signed intersections, including those behind the origin.
fn scan<const EXHAUSTIVE: bool>(
    d: V,
    faces: &[Face],
    bounds: &[Bounds],
    n: usize,
    ray: &mut [Vec<Hit>],
) -> Result<Vec<Measure>> {
    ensure!(
        d.is_finite()
            && (d.length_squared() - 1.).abs() < 1.0e-5
            && ray.len() == SIDE * SIDE
            && !bounds.is_empty(),
        "invalid projection frame"
    );
    let mut out = vec![Measure::default(); n];
    let axis = if d.z.abs() > d.x.abs().max(d.y.abs()) {
        V::X
    } else {
        V::Z
    };
    let x = (axis - d * d.dot(axis)).normalize();
    let y = x.cross(d);
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in bounds.iter().flat_map(Bounds::corners) {
        for (j, q) in [p.dot(x), p.dot(y)].into_iter().enumerate() {
            lo[j] = lo[j].min(q);
            hi[j] = hi[j].max(q);
        }
    }
    let dx = (hi[0] - lo[0]) / SIDE as f64;
    let dy = (hi[1] - lo[1]) / SIDE as f64;
    for r in ray.iter_mut() {
        r.clear();
    }
    let valid = dx.min(dy) * SIDE as f64 > 1e-6;
    for f in faces {
        out[f.owner].geometric += d.dot(f.area).abs();
        if !valid {
            continue;
        }
        let h = d.cross(f.v);
        let det = f.u.dot(h);
        if det.abs() <= RAY_EPSILON {
            continue;
        }
        let interval = |basis: V, origin: f64, pitch: f64| {
            if EXHAUSTIVE {
                return 0..SIDE;
            }
            // Recover coordinates in the plane whose basis vectors are perpendicular to d.
            // Correct the tiny lack of orthogonality from f32 Fibonacci quantization.
            let coord = |p: V| {
                let planar = p - d * (p.dot(d) / d.length_squared());
                let b = basis - d * (basis.dot(d) / d.length_squared());
                (planar.dot(b) / b.length_squared() - origin) / pitch - 0.5
            };
            let a = coord(f.p);
            let b = coord(f.p + f.u);
            let c = coord(f.p + f.v);
            let start = (a.min(b).min(c) - 1e-9).ceil().clamp(0.0, SIDE as f64) as usize;
            let end = ((a.max(b).max(c) + 1e-9).floor() + 1.0).clamp(0.0, SIDE as f64) as usize;
            start..end
        };
        let cols = interval(x, lo[0], dx);
        if cols.is_empty() {
            continue;
        }
        for j in interval(y, lo[1], dy) {
            let v = lo[1] + (j as f64 + 0.5) * dy;
            for i in cols.clone() {
                let u = lo[0] + (i as f64 + 0.5) * dx;
                let s = x * u + y * v - f.p;
                let b = s.dot(h) / det;
                if !(0.0..=1.0).contains(&b) {
                    continue;
                }
                let q = s.cross(f.u);
                let c = d.dot(q) / det;
                if c < 0.0 || b + c > 1.0 {
                    continue;
                }
                ray[j * SIDE + i].push(Hit {
                    t: f.v.dot(q) / det,
                    owner: f.owner,
                    instance: f.instance,
                    wood: f.wood,
                    front: det > 0.0,
                });
            }
        }
    }
    for r in ray.iter_mut() {
        composite(r, dx * dy, &mut out);
    }
    Ok(out)
}
fn hierarchy(fig: &VerifiedFig, m: &mut [Measure]) -> Result<()> {
    for i in (0..m.len()).rev() {
        if let Some(p) = fig.joints[i].parent {
            ensure!(p < i, "wind joint order");
            let copy = m[i];
            m[p].add(copy);
        }
    }
    Ok(())
}
fn fit_depth(dirs: &[V; DIRS], tau: &[f64; DIRS]) -> [f64; 9] {
    let mut a = [[0.0; 10]; 9];
    for (&d, &t) in dirs.iter().zip(tau) {
        let b = basis(d);
        for i in 0..9 {
            for j in 0..9 {
                a[i][j] += b[i] * b[j];
            }
            a[i][9] += t * b[i];
        }
    }
    let fallback = std::array::from_fn(|i| 4.0 * std::f64::consts::PI / DIRS as f64 * a[i][9]);
    for i in 0..9 {
        let mut p = i;
        for j in i + 1..9 {
            if a[j][i].abs() > a[p][i].abs() {
                p = j;
            }
        }
        if a[p][i].abs() < 1e-12 {
            return fallback;
        }
        a.swap(i, p);
        let pivot = a[i][i];
        for k in i..10 {
            a[i][k] /= pivot;
        }
        let row = a[i];
        for (j, r) in a.iter_mut().enumerate() {
            if i != j {
                let q = r[i];
                for k in i..10 {
                    r[k] -= q * row[k];
                }
            }
        }
    }
    std::array::from_fn(|i| a[i][9])
}
#[derive(Clone, Copy, Default)]
struct Moment {
    tensor: [f64; 6],
    first: [V; 3],
    area: f64,
    center_sum: V,
}
impl Moment {
    fn add(&mut self, m: Self) {
        for (v, a) in self.tensor.iter_mut().zip(m.tensor) {
            *v += a;
        }
        for (v, a) in self.first.iter_mut().zip(m.first) {
            *v += a;
        }
        self.area += m.area;
        self.center_sum += m.center_sum;
    }
    fn face(f: &Face) -> Self {
        let norm = f.area.length();
        let [x, y, z] = (f.area / norm).to_array();
        let tensor = [x * x, y * y, z * z, x * y, x * z, y * z].map(|a| a * norm);
        let c = f.p + (f.u + f.v) / 3.0;
        Self {
            tensor,
            first: std::array::from_fn(|i| c * tensor[i]),
            area: norm,
            center_sum: c * norm,
        }
    }
    fn center(self, base: V) -> V {
        if self.area > 1e-10 {
            self.center_sum / self.area
        } else {
            base
        }
    }
    fn offsets(self, tip: V, fallback: V) -> [[f64; 3]; 3] {
        std::array::from_fn(|i| {
            if self.tensor[i] > AREA_MIN {
                (self.first[i] / self.tensor[i] - tip).to_array()
            } else {
                (fallback - tip).to_array()
            }
        })
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Exposure {
    pub fit: Option<AreaFit>,
    pub projected: [f64; 6],
    pub offsets_m: [[f64; 3]; 3],
    pub depth: [f64; 9],
    pub analytic: bool,
}
/// Only this analyzer can construct a bake. The fields stay private so
/// callers cannot swap rows between otherwise valid input revisions.
pub(crate) struct Bake {
    rig_digest: [u8; 32],
    manifest: [u8; 32],
    rows: Vec<Exposure>,
    #[cfg(test)]
    coverage: Coverage,
    #[cfg(test)]
    revision: [u8; 32],
}
impl Bake {
    pub(crate) fn rows(
        &self,
        manifest: [u8; 32],
        rig: [u8; 32],
        count: usize,
    ) -> Result<&[Exposure]> {
        ensure!(
            self.manifest == manifest && self.rig_digest == rig && self.rows.len() == count,
            "wrong wind source revision"
        );
        Ok(&self.rows)
    }
    #[cfg(test)]
    pub(crate) fn coverage(&self) -> &Coverage {
        &self.coverage
    }
    #[cfg(test)]
    pub(crate) fn revision(&self) -> [u8; 32] {
        self.revision
    }
}
/// Tips in skeleton frame, Z up, metres. Bake once per verified geometry revision.
pub(crate) fn bake(fig: &VerifiedFig, tips: &[[f64; 3]], manifest: [u8; 32]) -> Result<Bake> {
    let n = fig.joints.len();
    ensure!(
        tips.len() == n && tips.iter().flatten().all(|x| x.is_finite()),
        "wind tips"
    );
    let Geometry {
        faces,
        bounds,
        revision,
        coverage,
    } = geometry(fig, tips, manifest)?;
    ensure!(
        coverage.ambiguous == 0
            && coverage.degenerate == 0
            && coverage.by_role.iter().all(|&count| count > 0),
        "incomplete verified wind geometry"
    );
    let _ = revision;
    let mut moments = vec![Moment::default(); n];
    let mut blades = vec![Moment::default(); fig.instances.len()];
    for f in &faces {
        let m = Moment::face(f);
        if f.wood {
            moments[f.owner].add(m)
        } else {
            blades[f.instance as usize - 1].add(m)
        }
    }
    // The assembly provider translates one area centroid for each blade.
    for (leaf, mut m) in fig.instances.iter().zip(blades) {
        ensure!(m.area > 0., "empty blade instance");
        let c = m.center_sum / m.area;
        m.first = std::array::from_fn(|i| c * m.tensor[i]);
        moments[leaf.joint as usize].add(m);
    }
    let own = moments
        .iter_mut()
        .zip(tips)
        .map(|(m, t)| {
            let c = m.center(V::from_array(*t));
            for i in 0..3 {
                if m.tensor[i] <= AREA_MIN {
                    m.first[i] = c * m.tensor[i];
                }
            }
            c
        })
        .collect::<Vec<_>>();
    for i in (0..n).rev() {
        if let Some(p) = fig.joints[i].parent {
            ensure!(p < i, "wind hierarchy");
            let m = moments[i];
            moments[p].add(m);
        }
    }
    let directions: [V; DIRS] = std::array::from_fn(direction);
    let axes = directions.map(|d| d.to_array());
    let mut rays = vec![Vec::new(); SIDE * SIDE];
    let mut table = vec![[Measure::default(); DIRS]; n];
    for (k, d) in directions.into_iter().enumerate() {
        let mut m = scan::<false>(d, &faces, &bounds, n, &mut rays)?;
        hierarchy(fig, &mut m)?;
        for (row, value) in table.iter_mut().zip(m) {
            row[k] = value;
        }
    }
    let mut rows = Vec::with_capacity(n);
    for (i, ((row, m), &tip)) in table.into_iter().zip(moments).zip(tips).enumerate() {
        let peak = row.iter().map(|a| a.geometric).fold(0.0, f64::max);
        let err = row
            .iter()
            .map(|a| (a.geometric - a.unshielded).abs())
            .fold(0.0, f64::max);
        let analytic = peak <= 0. || err > 0.05 * peak;
        let area = row.map(|a| if analytic { a.geometric } else { a.unshielded });
        let tau = row.map(|a| {
            if a.unshielded <= AREA_MIN {
                0.0
            } else {
                (-(a.intercepted / a.unshielded).clamp(1e-6, 1.0).ln()).clamp(0.0, 5.0)
            }
        });
        let fit = fit::fit(&axes, &area);
        let depth = fit_depth(&directions, &tau);
        ensure!(
            depth.iter().all(|c| c.is_finite()) && (peak <= 0.0 || fit.is_some()),
            "nonfinite projected exposure"
        );
        let offsets_m = m.offsets(V::from_array(tip), own[i]);
        ensure!(
            m.tensor
                .iter()
                .chain(offsets_m.iter().flatten())
                .all(|x| x.is_finite())
                && fit.is_none_or(|f| f.scale_m2.is_finite()
                    && f.relative_rms.is_finite()
                    && f.max_relative_error.is_finite()
                    && f.shape.iter().all(|v| v.is_finite())),
            "invalid measured aerodynamic area"
        );
        rows.push(Exposure {
            fit,
            projected: m.tensor,
            offsets_m,
            depth,
            analytic,
        });
    }
    Ok(Bake {
        rig_digest: fig.rig_digest,
        manifest,
        rows,
        #[cfg(test)]
        coverage,
        #[cfg(test)]
        revision,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accelerated_projection_keeps_all_signed_hits() -> Result<()> {
        let mut faces = Vec::new();
        let bounds = Bounds {
            lo: V::splat(-1.),
            hi: V::splat(1.),
        };
        let mut insert = |z: f64, reverse: bool, wood: bool, instance: u32, owner: usize| {
            let (mut u, mut v) = (V::X * 2., V::Y * 2.);
            if reverse {
                std::mem::swap(&mut u, &mut v);
            }
            faces.push(Face {
                p: V::new(-1., -1., z),
                u,
                v,
                area: u.cross(v) * 0.5,
                owner,
                instance,
                wood,
            });
        };
        insert(-0.4, false, false, 1, 1);
        insert(-0.4, true, false, 1, 1);
        insert(-0.4, true, false, 1, 1);
        insert(0.1, false, true, 0, 0);
        insert(0.2, true, true, 0, 0);
        faces.push(Face {
            p: V::ZERO,
            u: V::X,
            v: V::X * 2.,
            area: V::ZERO,
            owner: 0,
            instance: 0,
            wood: true,
        });
        let mut a = vec![Vec::new(); SIDE * SIDE];
        let mut b = a.clone();
        for d in [
            V::Z,
            -V::Z,
            V::X,
            direction(3),
            direction(26),
            direction(52),
        ] {
            let accelerated = scan::<false>(d, &faces, &[bounds], 2, &mut a)?;
            let exhaustive = scan::<true>(d, &faces, &[bounds], 2, &mut b)?;
            assert_eq!(accelerated, exhaustive);
            assert!(a == b);
            if d == V::Z {
                assert!(
                    a.iter()
                        .any(|r| r.iter().any(|h| h.t < 0.) && r.iter().any(|h| h.t > 0.))
                );
                assert!((accelerated[1].intercepted - accelerated[1].unshielded).abs() < 1e-11);
            }
        }
        assert!(scan::<false>(V::ZERO, &faces, &[bounds], 2, &mut a).is_err());
        assert_eq!(majority([1, 2, 3]), None);
        for j in [[1, 1, 2], [2, 1, 1], [1, 2, 1], [1; 3]] {
            assert_eq!(majority(j), Some(1));
        }
        Ok(())
    }
    #[test]
    fn ray_receivers_keep_both_materials_and_sides() {
        let h = Hit {
            t: 1.,
            owner: 0,
            instance: 1,
            wood: false,
            front: true,
        };
        for wood in [false, true] {
            let mut hit = [
                Hit { wood, ..h },
                Hit { wood, ..h },
                Hit {
                    wood,
                    front: false,
                    ..h
                },
                Hit {
                    owner: 1,
                    t: 2.,
                    instance: 2,
                    ..h
                },
            ];
            let mut out = [Measure::default(); 2];
            composite(&mut hit, 1., &mut out);
            assert_eq!(out[0].unshielded, 2.);
            let factor = if wood { (-WOOD_TAU).exp() } else { 1. };
            assert!((out[0].intercepted - 1. - factor).abs() < 1e-12);
            let transmission = if wood {
                (-2. * WOOD_TAU).exp()
            } else {
                (-BLADE_TAU).exp()
            };
            assert!((out[1].intercepted - transmission).abs() < 1e-14);
        }
    }
    #[test]
    fn basis_solver_and_singular_quadrature() {
        let d = std::array::from_fn(direction);
        let wanted = [1., 0.1, 0.04, 0.02, 0.03, 0., 0.1, -0.012, -0.0001];
        let t = d.map(|v| basis(v).into_iter().zip(wanted).map(|(a, b)| a * b).sum());
        for (x, y) in fit_depth(&d, &t).into_iter().zip(wanted) {
            assert!((x - y).abs() < 1e-12);
        }
        let repeated = fit_depth(&[V::Y; DIRS], &[1.; DIRS]);
        for (x, y) in repeated.into_iter().zip(basis(V::Y)) {
            assert!((x - 4. * std::f64::consts::PI * y).abs() < 1e-12);
        }
    }
}

#[cfg(test)]
mod proof {
    use super::*;
    #[test]
    fn calibrated_rows_belong_to_one_source_revision() -> Result<()> {
        let b = Bake {
            rig_digest: [1; 32],
            manifest: [2; 32],
            rows: Vec::new(),
            coverage: Coverage::default(),
            revision: [3; 32],
        };
        assert!(b.rows([2; 32], [1; 32], 0).is_ok());
        assert!(b.rows([2; 32], [9; 32], 0).is_err());
        assert!(b.rows([9; 32], [1; 32], 0).is_err());
        assert!(b.rows([2; 32], [1; 32], 1).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires the installed fig source"]
    fn all_physical_roles_and_valid_fits_are_present() -> Result<()> {
        use crate::rigid_vegetation::{source, wind_load::WindLoads};
        use anyhow::Context;
        let fig = VerifiedFig::load()?.context("missing verified fig")?;
        let loads = WindLoads::from_fig(&fig)?;
        let tips = loads
            .joints
            .iter()
            .map(|j| {
                let [x, y, z] = j.tip_m.as_dvec3().to_array();
                [x, z, y]
            })
            .collect::<Vec<_>>();
        let manifest = Sha256::digest(source::MANIFEST.as_bytes()).into();
        let data = bake(&fig, &tips, manifest)?;
        let coverage = data.coverage();
        assert_eq!(coverage.by_role, [64, 982, 6480, 33507, 78183, 521220]);
        assert_eq!(
            (
                coverage.active_instances,
                coverage.mixed,
                coverage.ambiguous,
                coverage.degenerate
            ),
            (26061, 1046, 0, 0)
        );
        let rows = data.rows(manifest, fig.rig_digest, 637)?;
        assert!(rows.iter().any(|r| r.analytic) && rows.iter().any(|r| !r.analytic));
        assert!(rows.iter().all(|r| {
            r.fit
                .is_some_and(|f| f.relative_rms < 0.10 && f.max_relative_error < 0.2)
        }));
        assert!(!rows[97..].iter().all(|r| r.depth == [0.; 9]));
        eprintln!(
            "directional revision {:02x?}, {coverage:?}",
            data.revision()
        );
        Ok(())
    }
}
