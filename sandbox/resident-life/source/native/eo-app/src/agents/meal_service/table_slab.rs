//! Measure the actual projecting disc, independently of the narrower post
//! and base. The native city installer and the CPU replay use the same test.
use eo_sim::interaction::TableTarget;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Slab {
    pub center: [f64; 2],
    pub radius: f32,
    pub underside: f32,
    pub top: f32,
}

impl Slab {
    pub(crate) fn target(self, origin: [f64; 2]) -> Option<TableTarget> {
        let target = TableTarget {
            center: [(self.center[0] - origin[0]) as f32, (self.underside + self.top) * 0.5,
                     (self.center[1] - origin[1]) as f32],
            radius: self.radius, underside: self.underside, top: self.top,
        };
        target.valid().then_some(target)
    }
}

type Triangle = [[f64; 3]; 3];
const EPS: f64 = 1e-5;

/// Both flat faces must cover the disc from its centre out to the bevel.
/// Count projected area only on the actual plane, and test radial coverage
/// rather than mistaking a cluster of disconnected triangles for a top.
fn face(triangles: &[Triangle], center: [f64; 3], radius: f64, y: f64) -> bool {
    let mut area = 0.;
    let mut samples = [false; 32];
    for &[a, b, c] in triangles {
        if [a, b, c].iter().any(|p| (p[1] - y).abs() > EPS) { continue; }
        let ab = [b[0] - a[0], b[2] - a[2]];
        let ac = [c[0] - a[0], c[2] - a[2]];
        let det = ab[0] * ac[1] - ab[1] * ac[0];
        if det.abs() < 1e-12 { continue; }
        area += det.abs() * 0.5;
        for (i, covered) in samples.iter_mut().enumerate() {
            if *covered { continue; }
            let angle = std::f64::consts::TAU * (i % 16) as f64 / 16.;
            let r = if i < 16 { 0.4 } else { 0.94 } * radius;
            let dx = center[0] + angle.cos() * r - a[0];
            let dz = center[2] + angle.sin() * r - a[2];
            let u = (dx * ac[1] - dz * ac[0]) / det;
            let v = (dz * ab[0] - dx * ab[1]) / det;
            *covered = u >= -EPS && v >= -EPS && u + v <= 1. + EPS;
        }
    }
    let ratio = area / (std::f64::consts::PI * radius * radius);
    (0.94..=1.001).contains(&ratio) && samples.into_iter().all(|hit| hit)
}

pub(crate) fn measure(
    triangles: &[Triangle], center: [f64; 3], radius: f64, height: f64,
) -> Option<Slab> {
    if !center.iter().all(|n| n.is_finite()) || !(0.18..=2.5).contains(&radius)
        || !(0.52..=1.3).contains(&height) || !triangles.iter().flatten().flatten().all(|n| n.is_finite())
    {
        return None;
    }
    let radial = |p: &[f64; 3]| (p[0] - center[0]).hypot(p[2] - center[2]);
    let points = triangles.iter().flatten();
    let top = points.clone().map(|p| p[1]).max_by(f64::total_cmp)?;
    let extent = points.clone().map(radial).max_by(f64::total_cmp)?;
    if (top - center[1] - height).abs() > EPS || (extent - radius).abs() > EPS
        || !face(triangles, center, radius, top)
    {
        return None;
    }
    // The underside is the highest other broad, horizontal plane. A post
    // flange, decorative rim or second flat cap cannot provide its height.
    let mut planes: Vec<_> = triangles.iter().filter_map(|tri| {
        let y = tri[0][1];
        ((0.005..=0.35).contains(&(top-y)) && tri.iter().all(|p| (p[1]-y).abs() <= EPS)
            && tri.iter().any(|p| radial(p) >= radius * 0.94)).then_some(y)
    }).collect();
    planes.sort_by(|a, b| b.total_cmp(a));
    planes.dedup_by(|a, b| (*a-*b).abs() <= EPS);
    let underside = planes.into_iter().find(|&y| face(triangles, center, radius, y))?;
    // A real continuous bevel or vertical side must join the two planes.
    // Project the near-edge bands onto height in every angular sector.
    let mut bands = [0_u8; 16];
    for tri in triangles {
        if tri.iter().any(|p| radial(p) < radius * 0.94 || p[1] < underside - EPS || p[1] > top + EPS) {
            continue;
        }
        let low = tri.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let high = tri.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        if high - low <= EPS { continue; }
        let x = tri.iter().map(|p| p[0] - center[0]).sum::<f64>();
        let z = tri.iter().map(|p| p[2] - center[2]).sum::<f64>();
        let sector = (z.atan2(x).rem_euclid(std::f64::consts::TAU)
            * (16. / std::f64::consts::TAU)) as usize % 16;
        for i in 0..8 {
            let y = underside + (top - underside) * (i as f64 + 0.5) / 8.;
            if low <= y && y <= high { bands[sector] |= 1 << i; }
        }
    }
    if bands.iter().any(|&mask| mask != u8::MAX) { return None; }
    let slab = Slab { center: [center[0], center[2]], radius: extent as f32,
        underside: underside as f32, top: top as f32 };
    slab.target(slab.center).map(|_| slab)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_round_slab_requires_both_full_faces_and_a_joined_rim() {
        let center = [100_000., 2., -40_000.];
        let point = |i: usize, height: f64| {
            let a = std::f64::consts::TAU * i as f64 / 72.;
            [center[0] + 0.34*a.cos(), center[1] + height, center[2] + 0.34*a.sin()]
        };
        let mut mesh = Vec::new();
        for i in 0..72 {
            let (a,b) = (point(i, 0.74), point(i+1, 0.74));
            let (c,d) = (point(i, 0.718), point(i+1, 0.718));
            mesh.extend([[[center[0], 2.74, center[2]], a, b],
                [[center[0], 2.718, center[2]], d, c], [a, c, b], [c, d, b]]);
        }
        let slab = measure(&mesh, center, 0.34, 0.74).unwrap();
        let target = slab.target([99_999., -40_002.]).unwrap();
        assert_eq!(target.center, [1., (2.718_f32 + 2.74_f32) * 0.5, 2.]);
        assert_eq!((target.underside, target.top), (2.718, 2.74));
        assert!(measure(&mesh, center, 0.30, 0.74).is_none());
        assert!(measure(&mesh, center, 0.34, 0.75).is_none());
        mesh.retain(|tri| tri.iter().all(|p| p[1] == tri[0][1]));
        assert!(measure(&mesh, center, 0.34, 0.74).is_none());
        mesh.retain(|tri| tri[0][1] > 2.73);
        assert!(measure(&mesh, center, 0.34, 0.74).is_none());
    }
}
