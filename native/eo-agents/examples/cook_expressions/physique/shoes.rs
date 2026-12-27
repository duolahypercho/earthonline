// SPDX-License-Identifier: Apache-2.0
//! Carry the measured shoe lasts in ankle frames. Keep the sole at grade
//! and audit skin coverage at ankle, instep and toe cross sections.
use super::mesh::Packed;
use anyhow::{Context, Result, ensure};
use glam::{Mat3, Vec2, Vec3, Vec3Swizzles};

struct Foot {
    ankle: Vec3,
    frame: Mat3,
    centre: Vec3,
    extent: Vec3,
}

impl Foot {
    fn new(body: &[Vec3], ankle: Vec3, ball: Vec3, side: f32) -> Result<Self> {
        let front = ((ball - ankle) * Vec3::new(1., 0., 1.))
            .try_normalize()
            .context("invalid foot axis")?;
        let frame = Mat3::from_cols(Vec3::Y.cross(front), Vec3::Y, front);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &p in body {
            if p.x * side > 0.025 && p.y < ankle.y + 0.015 {
                let local = frame.transpose() * (p - ankle);
                lo = lo.min(local);
                hi = hi.max(local);
            }
        }
        ensure!(
            lo.is_finite() && hi.is_finite() && (hi - lo).min_element() > 0.03 && ankle.y > 0.035,
            "invalid foot envelope"
        );
        Ok(Self {
            ankle,
            frame,
            centre: (lo + hi) * 0.5,
            extent: hi - lo,
        })
    }
}

fn section(points: &[Vec3], triangles: &[[usize; 3]], height: f32, side: f32) -> Vec<Vec2> {
    let mut out = Vec::new();
    for f in triangles {
        let p = f.map(|i| points[i]);
        if p.iter().any(|v| v.x * side < 0.025) {
            continue;
        }
        for (a, b) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
            if (a.y < height) != (b.y < height) {
                let q = a.lerp(b, (height - a.y) / (b.y - a.y));
                out.push(Vec2::new(q.x, q.z));
            }
        }
    }
    out
}

fn outline(mut points: Vec<Vec2>) -> Vec<Vec2> {
    points.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    points.dedup();
    let mut hull = Vec::new();
    for rev in [false, true] {
        let start = hull.len();
        for k in 0..points.len() {
            let p = if rev {
                points[points.len() - k - 1]
            } else {
                points[k]
            };
            while hull.len() >= start + 2 {
                let a: Vec2 = hull[hull.len() - 2];
                let b: Vec2 = hull[hull.len() - 1];
                if (b - a).perp_dot(p - b) > 0. {
                    break;
                }
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

fn padding(skin: &[Vec2], shoe: &[Vec2], centre: Vec2) -> Result<f32> {
    ensure!(
        shoe.len() >= 3 && !skin.is_empty(),
        "incomplete shoe coverage"
    );
    let mut scale = 1f32;
    for i in 0..shoe.len() {
        let a = shoe[i];
        let b = shoe[(i + 1) % shoe.len()];
        let outward = -(b - a).perp().normalize();
        let width = (a - centre).dot(outward);
        let support = skin
            .iter()
            .map(|&p| (p - centre).dot(outward))
            .fold(f32::NEG_INFINITY, f32::max);
        if support + 0.0005 > width {
            ensure!(width > 0., "shoe opening outside ankle frame");
            scale = scale.max((support + 0.0005) / width);
        }
    }
    Ok(scale)
}

pub(super) fn transfer(
    mesh: &Packed,
    source: &[Vec3],
    target: &[Vec3],
    triangles: &[[usize; 3]],
    bind: &[Vec3; 55],
    fitted: &[Vec3; 55],
) -> Result<Vec<Vec3>> {
    let mut points = mesh.points.clone();
    for (side, joint) in [(1., 49), (-1., 53)] {
        let old = Foot::new(source, bind[joint], bind[joint + 1], side)?;
        let new = Foot::new(target, fitted[joint], fitted[joint + 1], side)?;
        let stretch = new.extent / old.extent;
        ensure!(
            (stretch - Vec3::ONE).abs().max_element() < 0.15,
            "foot exceeds fitted last"
        );
        for p in &mut points {
            if p.x * side <= 0. {
                continue;
            }
            let local = old.frame.transpose() * (*p - old.ankle);
            let mut q = new.ankle + new.frame * ((local - old.centre) * stretch + new.centre);
            q.y = p.y * new.ankle.y / old.ankle.y;
            *p = q;
        }

        let mut sections = Vec::new();
        for mm in [12., 20., 30., 40., 50., 60., 70., 80.] {
            let height = mm * 0.001;
            if height > new.ankle.y * 0.95 {
                continue;
            }
            let skin = section(target, triangles, height, side);
            ensure!(!skin.is_empty(), "missing sole contact");
            sections.push((height, skin));
        }
        let centre = Vec2::new(new.ankle.x, new.ankle.z);
        for pass in 0..2 {
            let mut scale = 1f32;
            for (height, skin) in &sections {
                let shoe = outline(section(&points, &mesh.triangles, *height, side));
                scale = scale.max(padding(skin, &shoe, centre)?);
            }
            if scale <= 1.0001 {
                break;
            }
            ensure!(
                pass == 0 && scale <= 1.12,
                "shoe section requires excessive adjustment {scale}"
            );
            for p in &mut points {
                if p.x * side > 0. {
                    p.x = centre.x + (p.x - centre.x) * scale;
                    p.z = centre.y + (p.z - centre.y) * scale;
                }
            }
        }
    }
    Ok(points)
}

// The requested allowance is the exterior toe of this last measured
// beyond the longest source digit, along the ankle-to-ball axis. Keep
// the opening, ball and all trim bands in their original positions.
pub(super) fn toe_allowance(
    mesh: &Packed,
    encoded: &[u8],
    points: &mut [Vec3],
    body: &[Vec3],
    triangles: &[[usize; 3]],
    bind: &[Vec3; 55],
    millimetres: f32,
) -> Result<()> {
    ensure!(
        points.len() == mesh.points.len() && encoded.len() >= 16 + 52 * points.len(),
        "inconsistent shoe geometry"
    );
    ensure!(
        (32.0..=48.0).contains(&millimetres),
        "toe allowance must be 32–48 mm"
    );
    for (side, joint) in [(1., 49), (-1., 53)] {
        let foot = Foot::new(body, bind[joint], bind[joint + 1], side)?;
        let front = foot.frame.z_axis;
        let depth = |p: Vec3| (p - foot.ankle).dot(front);
        let ball = depth(bind[joint + 1]);
        let toe = foot.centre.z + 0.5 * foot.extent.z;
        let mut tip = f32::NEG_INFINITY;
        let mut lace = f32::NEG_INFINITY;
        for (i, &p) in points.iter().enumerate() {
            if side * p.x <= 0. {
                continue;
            }
            tip = tip.max(depth(p));
            // These are the same registered trim bands projected onto the
            // upper at import, with the sole on a separate part of the chart.
            let row = &encoded[16 + i * 52..];
            let v = f32::from_le_bytes(row[36..40].try_into().unwrap());
            if v >= 0.75 && p.y > 0.052 {
                lace = lace.max(depth(p));
            }
        }
        let start = (lace + 0.003).max(ball);
        let span = tip - start;
        let delta = toe + millimetres * 0.001 - tip;
        ensure!(
            lace.is_finite() && span >= 0.07 && delta.abs() <= 0.019,
            "requested toe allowance outside this last"
        );
        for p in points.iter_mut().filter(|p| p.x * side > 0.) {
            *p += front * toe_shift(depth(*p), start, span, delta);
        }
        // Audit the hidden foot as well as the visible ankle. The bottom
        // band is rubber below these sections, not a body contact.
        for mm in [12., 20., 30., 40., 50., 60., 70., 80.] {
            let height = mm * 0.001;
            if height > foot.ankle.y * 0.95 {
                continue;
            }
            let skin = section(body, triangles, height, side);
            let shoe = outline(section(points, &mesh.triangles, height, side));
            ensure!(
                padding(&skin, &shoe, foot.ankle.xz())? <= 1.0001,
                "toe adjustment reduced coverage at {mm} mm"
            );
        }
    }
    Ok(())
}

fn toe_shift(depth: f32, start: f32, span: f32, delta: f32) -> f32 {
    let t = ((depth - start) / span).clamp(0., 1.);
    delta * t * t * (3. - 2. * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toe_adjustment_keeps_the_anchors_and_cannot_reverse_the_profile() {
        let start = 0.15;
        let span = 0.07;
        for delta in [-0.019, 0.019] {
            let shifted = |z| z + toe_shift(z, start, span, delta);
            assert_eq!(shifted(0.), 0.);
            assert_eq!(shifted(start), start);
            assert!((shifted(start + span) - (start + span + delta)).abs() < 1e-6);
            let mut last = shifted(start);
            for i in 1..=100 {
                let next = shifted(start + span * i as f32 / 100.);
                assert!(next > last);
                last = next;
            }
        }
    }
}
