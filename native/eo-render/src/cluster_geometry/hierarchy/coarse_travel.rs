//! Compare the existing distant roof with cold camera roots on the same
//! asset. No upload, camera history, dither, or city-specific placement.
use crate::{
    cluster_geometry::{MISSING, cook_nanite_cached},
    hlod_bake::{MassingDesc, emit_massing_roof_tris},
    scene::{GpuObject, ObjectKind, Vertex},
};
use glam::{DVec2, DVec3, Vec3};

type Tri = [[f32; 3]; 3];

fn silhouette(tris: &[Tri], distance: f64, angle: f64) -> Vec<bool> {
    let outward = DVec3::new(angle.sin(), 0.33, angle.cos()).normalize();
    let right = DVec3::Y.cross(outward).normalize();
    let up = outward.cross(right);
    let mut mask = vec![false; 192 * 96];
    for tri in tris {
        let [a, b, c] = tri.map(|p| {
            let r = Vec3::from(p).as_dvec3() - DVec3::new(0., 18., 0.);
            DVec2::new(96.173, 48.271)
                + DVec2::new(r.dot(right), r.dot(up)) * (1600. / (distance - r.dot(outward)))
        });
        let lo = a.min(b).min(c).floor().as_uvec2();
        let hi = a.max(b).max(c).ceil().as_uvec2();
        assert!(hi.x < 192 && hi.y < 96);
        for y in lo.y..hi.y {
            for x in lo.x..hi.x {
                let q = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
                let edges = [
                    (b - a).perp_dot(q - a),
                    (c - b).perp_dot(q - b),
                    (a - c).perp_dot(q - c),
                ];
                if edges.iter().all(|&e| e >= 0.) || edges.iter().all(|&e| e <= 0.) {
                    mask[(192 * y + x) as usize] = true;
                }
            }
        }
    }
    mask
}

#[test]
fn nanite_cold_travel_compares_pinned_and_hlod_silhouettes() {
    let mut roof = Vec::new();
    assert!(emit_massing_roof_tris(
        &[[-8., -5.], [8., -5.], [8., 5.], [-8., 5.]],
        7,
        16.,
        &MassingDesc {
            form: 1.,
            ridge_rise: 4.,
            ..MassingDesc::default()
        },
        [0.4; 3],
        [0.3; 3],
        false,
        true,
        &mut roof
    ));
    let hlod: Vec<_> = roof.into_iter().map(|r| r.0).collect();
    // Refine every HLOD triangle into the exact same continuous surface.
    // Coincident vertices have no explicit normal or material split. The
    // reducer must detect the hard ridge while reducing both slopes.
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    const N: u32 = 16;
    for tri in &hlod {
        let [a, b, c] = tri.map(Vec3::from);
        let mut rows = Vec::new();
        for j in 0..=N {
            rows.push(vertices.len() as u32);
            for i in 0..=N - j {
                let pos = a + ((b - a) * (i as f32) + (c - a) * (j as f32)) / (N as f32);
                vertices.push(Vertex {
                    pos: pos.to_array(),
                    normal: 0,
                    color: 0x12,
                });
            }
        }
        for j in 0..N {
            for i in 0..N - j {
                let l = rows[j as usize] + i;
                let r = rows[j as usize + 1] + i;
                indices.extend([l, l + 1, r]);
                if i + 1 < N - j {
                    indices.extend([l + 1, r + 1, r]);
                }
            }
        }
    }
    let object = GpuObject::new(
        ObjectKind::Model,
        [-8., 16., -5.],
        [8., 20., 5.],
        0,
        indices.len() as u32,
        0,
    );
    let mut mesh = cook_nanite_cached(&vertices, &indices, &[object], &[0], None, &[]).unwrap();
    assert!(mesh.page_report.applied && !mesh.pages.is_empty());
    let cold_bytes = mesh.coarse_indices.len() * 4;
    let absent_bytes = mesh.pages.iter().map(|page| page.len() * 4).sum::<usize>();
    mesh.pages.clear();
    let mut pinned = Vec::new();
    let triangle = |words: &[u32]| [0, 1, 2].map(|i| vertices[words[i] as usize].pos);
    for c in mesh.clusters.iter().filter(|c| c.parent == 0) {
        let words = &mesh.coarse_indices[c.coarse_first as usize..];
        if c.page == MISSING {
            for &offset in &words[..c.coarse_count as usize / 3] {
                pinned.push(triangle(&indices[offset as usize..]));
            }
        } else {
            pinned.extend(
                words[..c.coarse_count as usize]
                    .chunks_exact(3)
                    .map(triangle),
            );
        }
    }
    assert!(!pinned.is_empty() && pinned.len() < indices.len() / 3);
    let full: Vec<_> = indices.chunks_exact(3).map(triangle).collect();
    eprintln!(
        "Cold root cut retains {:.1}% of detailed faces",
        100. * pinned.len() as f64 / full.len() as f64
    );
    let mut samples = 0;
    for (i, distance) in [
        320., 380., 470., 507.6, 600., 1350., 1450., 2048., 1350., 600., 380.,
    ]
    .into_iter()
    .enumerate()
    {
        let angle = i as f64 * 0.41;
        let expected = silhouette(&hlod, distance, angle);
        assert!(
            expected == silhouette(&full, distance, angle),
            "fixture {distance} m, {angle} rad"
        );
        let cold = silhouette(&pinned, distance, angle);
        let area = expected.iter().filter(|&&v| v).count();
        assert!(area > 0, "empty reference at {distance} m");
        let mismatch = expected.iter().zip(&cold).filter(|(a, b)| a != b).count();
        assert_eq!(mismatch, 0, "{distance} m, angle {angle} radians");
        samples += area;
    }
    eprintln!(
        "11 cold views, {samples} covered pixels, zero silhouette changes. HLOD {} tris, pinned {} tris, detailed {} tris. {cold_bytes} pinned index bytes, {absent_bytes} omitted page bytes.",
        hlod.len(),
        pinned.len(),
        indices.len() / 3
    );
}
