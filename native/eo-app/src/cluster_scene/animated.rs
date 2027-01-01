//! Only the three existing uploads driven by rotate_span_y preserve the
//! registered hinge, addresses, material and packed UV0 over the full swing.
use crate::house_furnishings::{DynamicVertSpan, StuccoHouseDynamic};
use eo_render::cluster_geometry::submission::animated::{Cutouts, Hinge};

pub(super) fn hinges(interior: &StuccoHouseDynamic) -> Cutouts<'_> {
    fn register<'a>(out: &mut Cutouts<'a>, hinge: [f64; 3], spans: &'a [DynamicVertSpan]) {
        let pivot = hinge.map(|v| v as f32);
        out.hinges.extend(spans.iter().map(|s| Hinge {
            first: s.vertex_at,
            rest: &s.rest,
            pivot,
        }));
    }
    let mut out = Cutouts::default();
    if let Some(door) = &interior.front_door {
        register(&mut out, door.hinge, &door.spans);
    }
    if let Some(gate) = &interior.entry_gate {
        register(&mut out, gate.hinge, &gate.spans);
    }
    for door in &interior.interior_doors {
        register(&mut out, door.hinge, &door.spans);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cluster_scene::camera_candidates, house_furnishings::DynamicEntryGate,
        house_interact::rotate_span_y,
    };
    use eo_render::{
        authored::{F_ALPHA_MASK, F_UV0_MAPS, GpuMaterial, pack_uv0_f16},
        cluster_geometry::cook_camera_material_pages,
        scene::{GpuObject, ObjectKind, Scene, Vertex},
    };
    use glam::Vec3;

    fn gate(n: u32) -> (Scene, GpuMaterial, StuccoHouseDynamic) {
        // Shared allocation with a leading vertex and a negative base. A pane
        // crossing 128 triangles must keep both halves during the same pose.
        let mut s = Scene {
            vertices: vec![Vertex {
                pos: [0.; 3],
                color: 0,
                normal: 0,
            }],
            indices: vec![],
            objects: vec![],
            stats: Default::default(),
            world_min: [120.; 3],
            world_max: [135.; 3],
        };
        for x in 0..=n {
            let u = x as f32 / n as f32;
            for v in [0., 1.] {
                s.vertices.push(Vertex {
                    pos: [129. + 2. * u, 128. + v, 128.],
                    normal: 0,
                    color: pack_uv0_f16([u, v]),
                });
            }
            if x < n {
                s.indices.extend([0, 2, 3, 0, 3, 1].map(|i| i + 2 * x + 2));
            }
        }
        let mut o = GpuObject::new(
            ObjectKind::Model,
            [125., 128., 125.],
            [131., 129., 131.],
            0,
            n * 6,
            -1,
        );
        o.material = 0;
        s.objects.push(o);
        let mut m = GpuMaterial::vertex_colour();
        m.flags = F_UV0_MAPS | F_ALPHA_MASK;
        m.layer = 0;
        m.base[3] = 0.5;
        let span = DynamicVertSpan {
            vertex_at: 1,
            rest: s.vertices[1..].to_vec(),
        };
        let interior = StuccoHouseDynamic {
            entry_gate: Some(DynamicEntryGate {
                hinge: [128.; 3],
                closed_centre: [130., 128.5, 128.],
                half: [1., 0.5, 0.],
                closed_yaw: 0.,
                swing_rad: 1.48,
                handle_world: [131., 128.5, 128.],
                spans: vec![span],
            }),
            ..Default::default()
        };
        (s, m, interior)
    }

    #[test]
    fn nanite_cutout_hinge_tracks_real_uploads_on_cold_and_warm_cooks() {
        let (s, m, mut interior) = gate(70);
        let dir = std::env::temp_dir().join(format!("eo-hinged-cutout-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let rows = [m];
        let mut features = eo_render::look::shader_features();
        features.park_aaa = true;
        for warm in [false, true] {
            if warm {
                // The cached vertices are unchanged. The next owner has a
                // different pivot, so yesterday's envelope cannot be reused.
                interior.entry_gate.as_mut().unwrap().hinge[0] -= 2.;
            }
            let gate = interior.entry_gate.as_ref().unwrap();
            let span = &gate.spans[0];
            let mut writes = vec![];
            interior.extend_motion_ranges(&mut writes);
            let mut live = hinges(&interior);
            let ids = eo_render::look::with_shader_features(features, || {
                camera_candidates(
                    &s,
                    [128.; 2],
                    Some(420),
                    Some(&rows),
                    None,
                    &writes,
                    &mut live,
                )
            });
            assert_eq!(ids, [0]);
            assert!(live.owns(0));
            let mut mesh = cook_camera_material_pages(
                &s.vertices,
                &s.indices,
                &s.objects,
                &ids,
                Some(&dir),
                &ids,
                true,
                &rows,
            )
            .unwrap();
            assert_eq!(mesh.cache_hit, warm);
            assert_eq!(mesh.object_ids, [0]);
            assert!(mesh.clusters.len() >= 2);
            assert!(mesh.clusters.iter().all(|c| c.min[0] >= 129.));
            assert!(live.install(&mut mesh));
            let pivot = Vec3::from(gate.hinge.map(|v| v as f32));
            for step in -16..=16 {
                let posed = rotate_span_y(span, pivot, step as f32 * std::f32::consts::PI / 16.);
                for c in &mesh.clusters {
                    for (p, rest) in posed.iter().zip(&span.rest) {
                        assert_eq!(p.color, rest.color);
                        assert!((0..3).all(|k| c.min[k] <= p.pos[k] && p.pos[k] <= c.max[k]));
                    }
                }
            }
            let mut offsets = mesh.coarse_indices.clone();
            offsets.sort_unstable();
            assert!(offsets.into_iter().eq((0..420).step_by(3)));
            mesh.clusters[1].source_or_cone = 1;
            assert!(!live.install(&mut mesh));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn nanite_cutout_hinge_requires_one_complete_live_owner_and_enabled_camera() {
        let (mut s, m, interior) = gate(1);
        let select = |s: &Scene, m, city, on, writes: &[_]| {
            let mut features = eo_render::look::shader_features();
            features.park_aaa = on;
            eo_render::look::with_shader_features(features, || {
                camera_candidates(
                    s,
                    [128.; 2],
                    city,
                    Some(&[m]),
                    None,
                    writes,
                    &mut hinges(&interior),
                )
            })
        };
        assert_eq!(select(&s, m, Some(6), true, &[1..5]), [0]);
        assert!(select(&s, m, None, true, &[1..5]).is_empty());
        assert!(select(&s, m, Some(6), false, &[1..5]).is_empty());
        assert!(select(&s, m, Some(6), true, &[1..4]).is_empty());
        assert!(select(&s, m, Some(6), true, &[1..5, 3..4]).is_empty());
        assert!(select(&s, m, Some(6), true, &[1..3, 3..5]).is_empty());
        assert!(select(&s, GpuMaterial::vertex_colour(), Some(6), true, &[1..5]).is_empty());
        s.vertices[2].normal = 26 << 24;
        assert!(select(&s, m, Some(6), true, &[1..5]).is_empty());
        s.vertices[2].normal = 0;
        s.vertices[2].color = pack_uv0_f16([0.5, 0.5]);
        assert!(select(&s, m, Some(6), true, &[1..5]).is_empty());
    }
}
