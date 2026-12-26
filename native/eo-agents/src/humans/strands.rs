//! Small groups of escaping hairs for the closest mesh. Follow the actual
//! swept guides, including the change of direction around the temple.
use super::{Mesh, Paint, Shape, Vec3};
use std::f32::consts::{PI, TAU};

pub(super) fn feather(mesh: &mut Mesh, s: &Shape) {
    let scalp = s.chin + Vec3::Y * 0.14;
    let guides: Vec<_> = mesh
        .points
        .iter()
        .filter_map(|v| matches!(v.part.as_str(), "hair.flow" | "hair.fade").then_some(v.p))
        .collect();
    let mut seed = 0x71ad43u32;
    let mut uniform = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.
    };
    mesh.joint(s.head);
    mesh.part("hair.fibre");
    for guide in guides.chunks_exact(30) {
        let centers: [Vec3; 15] = std::array::from_fn(|i| guide[2 * i].midpoint(guide[2 * i + 1]));
        let phase = uniform() * TAU;
        let loose = uniform() < 0.16;
        let arc = 0.00048 + uniform() * if loose { 0.0025 } else { 0.00094 };
        let bank = uniform() * 2. - 1.;
        let count = if uniform() < 0.28 { 2 } else { 1 };
        for child in 0..count {
            let width = 0.000064 + uniform() * 0.000067;
            let drift = (uniform() - 0.5) * if loose { 0.0027 } else { 0.0013 };
            let roll = phase + child as f32 * 0.62;
            let dye = [0.79, 0.94, 1.08, 1.21, 1.41][(uniform() * 5.) as usize];
            let end = 11 + (uniform() * 4.) as usize;
            let base = mesh.points.len() as u32;
            for i in 0..=end {
                let t = i as f32 / end as f32;
                let lift = (t * PI).sin().max(0.);
                let tangent = centers[(i + 1).min(14)] - centers[i.saturating_sub(1)];
                let radial = (centers[i] - scalp).normalize();
                let span = tangent.cross(radial).normalize_or_zero();
                // Each group fans out in the middle, then nests in the parent
                // ribbon. This pins both ends during turns and hair morphs.
                let side = (guide[2 * i + 1] - guide[2 * i]) * (0.34 * bank);
                let center = centers[i]
                    + side
                    + radial
                        * (arc * lift * (1. + 0.34 * (roll + t * 7.).sin())
                            - 0.00015 * (1. - lift))
                    + span * (drift * lift * (phase + t * 4.2).cos());
                let half = width * (1. - 0.89 * t.powi(3)) * (0.83 + 0.17 * lift);
                for sign in [-1., 1.] {
                    mesh.point(center + span * (sign * half), Paint::Hair(dye));
                }
                if i > 0 {
                    let a = base + 2 * (i - 1) as u32;
                    mesh.indices.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
                }
            }
        }
    }
}

// Index the front of the face once, then interpolate depth at each follicle.
pub(super) fn skin_depth(
    mesh: &Mesh,
    bottom: f32,
    top: f32,
) -> impl Fn(Vec3) -> Option<f32> + use<> {
    let column = |x: f32| ((x * 400. + 32.) as usize).min(63);
    let mut columns: [Vec<[Vec3; 3]>; 64] = std::array::from_fn(|_| Vec::new());
    for tri in mesh.indices.chunks_exact(3) {
        let vertices = [tri[0], tri[1], tri[2]].map(|i| &mesh.points[i as usize]);
        if vertices.iter().any(|v| {
            !matches!(v.paint, Paint::Skin(_))
                || !(matches!(v.part.as_str(), "head" | "nose") || v.part.starts_with("eyelid."))
        }) {
            continue;
        }
        let [a, b, c] = vertices.map(|v| v.p);
        let low = a.min(b).min(c);
        let high = a.max(b).max(c);
        if low.y > top || high.y < bottom || high.z < 0. {
            continue;
        }
        for list in &mut columns[column(low.x)..=column(high.x)] {
            list.push([a, b, c]);
        }
    }
    // Interpolate depth on the frontmost skin triangle at each follicle.
    move |p: Vec3| {
        let mut depth = None::<f32>;
        for &[a, b, c] in &columns[column(p.x)] {
            let u = (b - a).truncate();
            let v = (c - a).truncate();
            let q = (p - a).truncate();
            let area = u.perp_dot(v);
            if area.abs() < 1e-14 {
                continue;
            }
            let s = q.perp_dot(v) / area;
            let t = u.perp_dot(q) / area;
            if s >= -1e-5 && t >= -1e-5 && s + t <= 1.00001 {
                let z = a.z + s * (b.z - a.z) + t * (c.z - a.z);
                depth = Some(depth.map_or(z, |d| d.max(z)));
            }
        }
        depth
    }
}

// Fit against the finished skin. Keep the hair triangles in their original
// order for existing skin tile records.
pub(super) fn seat_brows(mesh: &mut Mesh) {
    let surface = skin_depth(mesh, 1.65, 1.70);
    let mut start = 0;
    while start < mesh.points.len() {
        if !mesh.points[start].part.starts_with("brow.") {
            start += 1;
            continue;
        }
        let shaft = &mut mesh.points[start..start + 12];
        start += shaft.len();
        let mut centers = [Vec3::ZERO; 4];
        for (center, ring) in centers.iter_mut().zip(shaft.chunks_exact(3)) {
            *center = (ring[0].p + ring[1].p + ring[2].p) / 3.;
        }
        let span = (centers[3] - centers[0]).truncate().length();
        let grain = (centers[0].x * 3733. + centers[0].y * 1679.).sin();
        let lift = (span * (0.084 + 0.024 * grain)).clamp(0.00013, 0.00076);
        let offsets = [-0.000085, lift * 0.67, lift, lift * (0.65 + 0.19 * grain)];
        for ((center, ring), offset) in centers.iter().zip(shaft.chunks_exact_mut(3)).zip(offsets) {
            let dz = surface(*center).unwrap_or(center.z) + offset - center.z;
            for v in ring {
                v.p.z += dz;
            }
        }
    }
}

#[test]
fn tapered_fibres_follow_the_head_only_at_portrait_distance() {
    use super::BodyStyle;
    for style in [BodyStyle::SculptedTraining, BodyStyle::CloseupTraining] {
        for detail in [0, 1] {
            let shape = style.shape(0, detail);
            let mesh = Mesh::build(&shape);
            let mut strands = 0;
            for tri in mesh.indices.chunks_exact(3) {
                let points = [tri[0], tri[1], tri[2]].map(|i| &mesh.points[i as usize]);
                if points[0].part != "hair.fibre" {
                    continue;
                }
                assert!(
                    points
                        .iter()
                        .all(|p| p.part == "hair.fibre" && p.w == (shape.head, shape.head, 0.))
                );
                let [a, b, c] = points.map(|p| p.p);
                assert!((b - a).cross(c - a).length() > 1.0e-11);
                if tri[0] + 1 == tri[1] && tri[1] + 1 == tri[2] {
                    assert!(a.distance(b) < 0.00028);
                }
                strands += 1;
            }
            assert_eq!(strands > 0, style.closeup() && detail == 0);
        }
    }
}
