// SPDX-License-Identifier: Apache-2.0
//! Transfer the measured scalp shell and rigid flyaway ribbons of an r05 actor.
//! EOHR stores offsets in the live triangle frame. Its roots move with the skin
//! automatically, so only the world-space bounds need updating.
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3, Vec3};
use std::collections::BTreeMap;

const SKIN: usize = 24_408;
const FACES: usize = 48_004;
const CURVES: usize = 111_789;
const KNOTS: usize = 16;
const SHELL: usize = 1_729;
const RIBBONS: usize = 8_200;
const VERTICES: usize = 107_329;
const INDICES: usize = 277_092;
const STRIDE: usize = 52;
const LIMIT: f64 = 0.008;

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

fn scalar(bytes: &[u8]) -> f32 {
    f32::from_bits(word(bytes))
}

fn vector(bytes: &[u8]) -> Vec3 {
    Vec3::new(scalar(bytes), scalar(&bytes[4..]), scalar(&bytes[8..]))
}

fn write_vector(dst: &mut [u8], v: Vec3) {
    for (bytes, x) in dst.chunks_exact_mut(4).zip(v.to_array()) {
        bytes.copy_from_slice(&x.to_le_bytes());
    }
}

fn frame([a, b, c]: [DVec3; 3]) -> Result<DMat3> {
    let x = (b - a).try_normalize().context("collapsed scalp edge")?;
    let z = x
        .cross(c - a)
        .try_normalize()
        .context("collapsed scalp triangle")?;
    Ok(DMat3::from_cols(x, z.cross(x), z))
}

// Project onto the triangle, testing its edges when the projection is outside.
fn closest(p: DVec3, tri: [DVec3; 3]) -> (DVec3, DVec3) {
    let [a, b, c] = tri;
    let n = (b - a).cross(c - a);
    let u = (b - p).cross(c - p).dot(n) / n.length_squared();
    let v = (c - p).cross(a - p).dot(n) / n.length_squared();
    let bary = DVec3::new(u, v, 1. - u - v);
    if bary.min_element() >= 0. {
        return (a * u + b * v + c * bary.z, bary);
    }
    let mut best = (a, DVec3::X);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let edge = tri[j] - tri[i];
        let t = ((p - tri[i]).dot(edge) / edge.length_squared()).clamp(0., 1.);
        let q = tri[i] + edge * t;
        if p.distance_squared(q) < p.distance_squared(best.0) {
            best = (q, DVec3::AXES[i] * (1. - t) + DVec3::AXES[j] * t);
        }
    }
    best
}

struct Binding {
    from: DVec3,
    to: DVec3,
    rotation: DMat3,
}

impl Binding {
    fn point(&self, p: Vec3) -> Vec3 {
        (self.to + self.rotation * (p.as_dvec3() - self.from)).as_vec3()
    }
}

struct Surface {
    triangles: Vec<([DVec3; 3], [DVec3; 3])>,
    bins: BTreeMap<[i32; 3], Vec<usize>>,
}

fn cell(p: DVec3) -> [i32; 3] {
    (p * 50.).floor().as_ivec3().to_array()
}

impl Surface {
    fn new(source: &[Vec3], target: &[Vec3], triangles: &[[usize; 3]]) -> Result<Self> {
        ensure!(
            source.len() == target.len() && source.len() >= SKIN && triangles.len() >= FACES,
            "missing scalp support"
        );
        let mut surface = Self {
            triangles: Vec::with_capacity(FACES),
            bins: BTreeMap::new(),
        };
        for (i, tri) in triangles[..FACES].iter().enumerate() {
            ensure!(
                tri.iter().all(|&j| j < SKIN),
                "scalp triangle outside face prefix"
            );
            let a = tri.map(|j| source[j].as_dvec3());
            let b = tri.map(|j| target[j].as_dvec3());
            let lo = a[0].min(a[1]).min(a[2]);
            let hi = a[0].max(a[1]).max(a[2]);
            ensure!(
                a.iter()
                    .chain(&b)
                    .all(|p| p.is_finite() && p.abs().max_element() < 3.)
                    && (hi - lo).max_element() <= 0.03,
                "invalid scalp support {i}"
            );
            frame(a)?;
            frame(b)?;
            surface.triangles.push((a, b));
            // Every triangle within the search radius overlaps this cell.
            // Preserve the source order for deterministic ties at a seam.
            let min = cell(lo - DVec3::splat(LIMIT));
            let max = cell(hi + DVec3::splat(LIMIT));
            for x in min[0]..=max[0] {
                for y in min[1]..=max[1] {
                    for z in min[2]..=max[2] {
                        surface.bins.entry([x, y, z]).or_default().push(i);
                    }
                }
            }
        }
        Ok(surface)
    }

    fn bind(&self, p: DVec3) -> Result<Binding> {
        let candidates = self.bins.get(&cell(p)).context("scalp root outside skin")?;
        let mut nearest = None;
        let mut distance = LIMIT * LIMIT;
        for &i in candidates {
            let (q, bary) = closest(p, self.triangles[i].0);
            let d = q.distance_squared(p);
            if d < distance {
                distance = d;
                nearest = Some((i, q, bary));
            }
        }
        let (i, from, w) = nearest.context("scalp root more than 8 mm from skin")?;
        let (old, new) = self.triangles[i];
        Ok(Binding {
            from,
            to: new[0] * w.x + new[1] * w.y + new[2] * w.z,
            rotation: frame(new)? * frame(old)?.transpose(),
        })
    }
}

fn groom_bounds(bytes: &[u8], surface: &Surface) -> Result<[Vec3; 2]> {
    ensure!(
        bytes.len() == 72 + CURVES * (32 + KNOTS * 16)
            && &bytes[..4] == b"EOHR"
            && bytes[4..32].chunks_exact(4).map(word).eq([
                1,
                0,
                3,
                CURVES as u32,
                KNOTS as u32,
                0,
                FACES as u32
            ])
            && word(&bytes[68..]) == 0,
        "invalid measured scalp header"
    );
    // The high-density strands extend slightly past the proxy mesh. Bound
    // their live positions in the same triangle frame as the skinning pass.
    let (roots, controls) = bytes[72..].split_at(CURVES * 32);
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = -lo;
    let mut priority = 0.;
    for (root, knots) in roots
        .chunks_exact(32)
        .zip(controls.chunks_exact(KNOTS * 16))
    {
        let u = scalar(&root[4..]);
        let v = scalar(&root[8..]);
        let radius = scalar(&root[12..]);
        let tip = scalar(&root[16..]);
        let next = scalar(&root[28..]);
        ensure!(
            (word(root) as usize) < FACES
                && u >= 0.
                && v >= 0.
                && u + v <= 1.
                && (5e-6..=0.001).contains(&radius)
                && (2e-6..=radius).contains(&tip)
                && scalar(&root[20..]) == 1.
                && (priority..1.).contains(&next),
            "invalid measured scalp root"
        );
        priority = next;
        let tri = surface.triangles[word(root) as usize].1;
        let origin = tri[0] * u as f64 + tri[1] * v as f64 + tri[2] * (1. - u as f64 - v as f64);
        let basis = frame(tri)?;
        for (i, knot) in knots.chunks_exact(16).enumerate() {
            let local = vector(knot);
            let mm = scalar(&knot[12..]);
            ensure!(
                local.length_squared() <= 1.
                    && (i != 0 || local == Vec3::ZERO)
                    && mm > 0.
                    && mm <= 1.,
                "invalid measured scalp knot"
            );
            let p = (origin + basis * local.as_dvec3()).as_vec3();
            let pad = Vec3::splat(mm * 0.001);
            lo = lo.min(p - pad);
            hi = hi.max(p + pad);
        }
    }
    ensure!(
        lo.abs().max_element() < 3. && hi.abs().max_element() < 3.,
        "invalid fitted groom bounds"
    );
    Ok([lo, hi])
}

fn fit_mesh(bytes: &[u8], surface: &Surface) -> Result<Vec<u8>> {
    ensure!(
        bytes.len() == 16 + STRIDE * VERTICES + 4 * INDICES
            && &bytes[..4] == b"EOH1"
            && word(&bytes[4..]) as usize == VERTICES
            && word(&bytes[8..]) as usize == INDICES
            && word(&bytes[12..]) == 0,
        "unexpected scalp attachment layout"
    );
    let mut result = bytes.to_vec();
    let (rows, indices) = result[16..].split_at_mut(STRIDE * VERTICES);
    let mut rows = rows.chunks_exact_mut(STRIDE).collect::<Vec<_>>();
    let mut group = vec![0; VERTICES];
    let mut ribbons = 0;
    let mut start = 0;
    while start < VERTICES {
        let end = if start < SHELL {
            ensure!(
                rows[start][48] == 0xfd && rows[start][51] == 0x06,
                "invalid scalp shell"
            );
            start + 1
        } else {
            let mut end = start;
            let mut prev = -1.;
            while end < VERTICES {
                let v = scalar(&rows[end][28..]);
                if end > start && v == 0. {
                    break;
                }
                let pair = rows.get(end..end + 2).context("incomplete scalp ribbon")?;
                ensure!(
                    scalar(&pair[0][24..]) == 0.
                        && scalar(&pair[1][24..]) == 1.
                        && pair
                            .iter()
                            .all(|r| r[48] == 1 && r[51] == 0x86 && scalar(&r[28..]) == v)
                        && v > prev
                        && v <= 1.
                        && (end > start || v == 0.),
                    "invalid scalp ribbon row"
                );
                prev = v;
                end += 2;
            }
            ensure!(prev == 1., "missing scalp ribbon tip");
            ribbons += 1;
            end
        };
        group[start..end].fill(ribbons);
        let root = if start < SHELL {
            vector(rows[start]).as_dvec3()
        } else {
            (vector(rows[start]).as_dvec3() + vector(rows[start + 1]).as_dvec3()) * 0.5
        };
        let binding = surface.bind(root)?;
        for row in &mut rows[start..end] {
            let p = vector(row);
            let n = vector(&row[12..]);
            ensure!(
                p.is_finite() && p.abs().max_element() < 3. && (n.length() - 1.).abs() < 0.001,
                "invalid scalp attachment vertex"
            );
            let moved = binding.point(p);
            ensure!(
                moved.is_finite() && moved.abs().max_element() < 3.,
                "invalid fitted hair"
            );
            write_vector(row, moved);
            write_vector(
                &mut row[12..],
                (binding.rotation * n.as_dvec3()).normalize().as_vec3(),
            );
        }
        start = end;
    }
    ensure!(ribbons == RIBBONS, "unexpected scalp ribbon count");
    for tri in indices.chunks_exact(12) {
        let ids = [0, 4, 8].map(|j| word(&tri[j..]) as usize);
        ensure!(
            ids.iter()
                .all(|&j| j < VERTICES && group[j] == group[ids[0]]),
            "invalid scalp attachment triangle"
        );
        let old = ids.map(|j| vector(&bytes[16 + j * STRIDE..]));
        let new = ids.map(|j| vector(rows[j]));

        let [a, b, c] = new;
        let cross = (b - a).cross(c - a);
        ensure!(cross.length_squared() > 0., "collapsed scalp attachment");
        if ids[0] < SHELL {
            let normal = ids.map(|i| vector(&rows[i][12..]));
            ensure!(
                cross.dot(normal[0] + normal[1] + normal[2]) > 0.,
                "inverted scalp shell"
            );
        }
        for j in 0..3 {
            let k = (j + 1) % 3;
            let before = old[j].distance(old[k]);
            let after = new[j].distance(new[k]);
            let limit = if ids[0] < SHELL {
                0.15 * before + 0.00005
            } else {
                0.000001
            };
            ensure!(
                (before - after).abs() <= limit,
                "stretched scalp attachment"
            );
        }
    }
    Ok(result)
}

fn bounds(bytes: &[u8]) -> [Vec3; 2] {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = -lo;
    for row in bytes[16..16 + STRIDE * VERTICES].chunks_exact(STRIDE) {
        let p = vector(row);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    [lo, hi]
}

pub fn refit(
    parts: &mut BTreeMap<String, Vec<u8>>,
    source: &[Vec3],
    target: &[Vec3],
    triangles: &[[usize; 3]],
) -> Result<()> {
    let groom = parts
        .get("scalp.eohair")
        .context("missing measured scalp")?;
    let surface = Surface::new(source, target, triangles)?;
    let [mut lo, mut hi] = groom_bounds(groom, &surface)?;
    let hair = parts.get("hair.eom").context("missing scalp attachment")?;
    let alt = parts
        .get("hair_alt.eom")
        .context("missing alternate scalp attachment")?;
    let fitted = fit_mesh(hair, &surface)?;
    let alternate = if alt == hair {
        fitted.clone()
    } else {
        fit_mesh(alt, &surface)?
    };
    let [old_lo, old_hi] = bounds(hair);
    ensure!(
        vector(&groom[32..]).cmple(old_lo).all() && vector(&groom[44..]).cmpge(old_hi).all(),
        "scalp bounds do not match the source attachment"
    );
    if source == target {
        return Ok(());
    }
    for mesh in [&fitted, &alternate] {
        let [a, b] = bounds(mesh);
        lo = lo.min(a);
        hi = hi.max(b);
    }
    let groom = parts
        .get_mut("scalp.eohair")
        .context("missing measured scalp")?;
    write_vector(&mut groom[32..], lo);
    write_vector(&mut groom[44..], hi);
    parts.insert("hair.eom".into(), fitted);
    parts.insert("hair_alt.eom".into(), alternate);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachment_follows_the_triangle_without_scaling_a_ribbon() {
        let old = [DVec3::ZERO, 0.01 * DVec3::X, 0.01 * DVec3::Y];
        let offset = DVec3::new(0.1, 1.5, 0.2);
        let new = [offset, offset + 0.012 * DVec3::Y, offset + 0.008 * DVec3::Z];
        let support = Surface {
            triangles: vec![(old, new)],
            bins: BTreeMap::from([([0; 3], vec![0])]),
        };
        let root = DVec3::new(0.002, 0.003, 0.001);
        let binding = support.bind(root).unwrap();
        let expected = offset + DVec3::new(0.001, 0.0024, 0.0024);
        let tip = root + DVec3::new(0.008, 0.003, 0.012);
        let start = binding.point(root.as_vec3());
        let end = binding.point(tip.as_vec3());
        assert!(start.as_dvec3().distance(expected) < 1e-7);
        assert!((start.distance(end) as f64 - root.distance(tip)).abs() < 1e-7);
        assert!(support.bind(DVec3::splat(0.015)).is_err());
    }

    #[test]
    fn projection_uses_the_nearest_edge_and_rejects_collapsed_support() {
        let triangle = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let (point, weights) = closest(DVec3::ONE, triangle);
        assert_eq!(point, DVec3::new(0.5, 0.5, 0.));
        assert_eq!(weights, DVec3::new(0., 0.5, 0.5));
        assert!(frame([DVec3::ZERO, DVec3::X, -DVec3::X]).is_err());
    }
}
