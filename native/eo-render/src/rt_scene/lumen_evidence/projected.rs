//! One committed static hit in a saved Lumen query pass. Store it immediately
//! after traversal, before the wave split, shading or card reuse can supply
//! another source. The existing contact readback always ends in its 12 words.
use anyhow::{Result, ensure};
use glam::Vec3;
use serde_json::{Value, json};

const WORDS: usize = 32;
const BYTES: usize = WORDS * 4;
const CORNERS: usize = crate::gi_contact::evidence::corner::BYTES as usize;
const LANDMARK: u32 = crate::scene::ObjectKind::Landmark as u32;
const GEOMETRIC: i32 = crate::park_pbr4k::GEOMETRIC_HEIGHT;

pub(crate) fn bytes() -> u64 {
    let args = crate::rt_gi::process_args();
    if super::enabled()
        && crate::gi_contact::requested()
        && args.iter().any(|a| a == "--clip")
        && crate::facade::last_switch(args, "--cluster-view", "--no-cluster-view")
        && crate::facade::last_switch(args, "--park-aaa-assets", "--no-park-aaa-assets")
    {
        BYTES as u64
    } else {
        0
    }
}

pub(crate) fn instrument(scene: &mut String, pass: &str) {
    use crate::rt_waves::swap;
    // Only the query pass. The receiver uses this tail for GI contacts
    // and the card producer may resolve a stored intersection instead.
    if !pass.contains("fn rt_trace(") || pass.contains("fn lp_receiver(") || bytes() == 0 {
        return;
    }
    if scene.contains("texels: array<LcTexel>,") {
        swap(
            scene,
            "texels: array<LcTexel>,",
            "texels: array<LcTexel,76800>,",
        );
    }
    swap(
        scene,
        "// lc:records",
        "projected_tail: array<atomic<u32>>,",
    );
    // rt_waves::split_query splits at the same declaration. The observer
    // follows the committed result into rt_hit_trace, never rt_hit_shade.
    let marker = "    var r: RtHit;\n    r.t = tmax;";
    swap(
        scene,
        marker,
        &format!(
            "    if (lc.settings.y != 0u && h.kind == RAY_QUERY_INTERSECTION_TRIANGLE && (h.instance_custom_data & RT_DYN_BIT) == 0u) {{\n\
         lc_projected_hit(h, o, d, tmin, tmax);\n    }}\n{marker}"
        ),
    );
    let tag = crate::landmarks::detail_surface_tag(Some("park-bridge-cobble"), None)
        .expect("registered projected surface");
    // Guard the full allocation, including optional visibility storage
    // before the records. A single atomic elects one writer for all fields.
    scene.push_str(&format!(r#"
fn lc_projected_hit(h: RayIntersection, o: vec3f, d: vec3f, lo: f32, hi: f32) {{
    let g = rt_geos[h.instance_custom_data + h.geometry_index];
    if ((g.kind & 255u) != {LANDMARK}u) {{ return; }}
    let m = rt_fetch_mat(g.material);
    if ((m.flags & RT_F_VERTEX_COLOUR) == 0u || m.rough_flatten != {tag:?} ||
        m.base.a != 1. || m.emissive.w < 0. || (m.layer != -1 && m.layer != {GEOMETRIC})) {{ return; }}
    let end = arrayLength(&lc.projected_tail);
    if (end < {offset}u) {{ return; }}
    let at = end - {offset}u;
    if (atomicAdd(&lc.projected_tail[at], 1u) != 0u) {{ return; }}
    let first = g.first_index + 3u * h.primitive_index;
    let a = rt_vpos(g.base_vertex + rt_idx[first]);
    let b = rt_vpos(g.base_vertex + rt_idx[first + 1u]);
    let c = rt_vpos(g.base_vertex + rt_idx[first + 2u]);
    let record = array<u32, 31>(
        g.kind & 255u, g.material, bitcast<u32>(m.layer), g.first_index, g.base_vertex,
        h.instance_index, h.instance_custom_data, h.geometry_index, h.primitive_index,
        bitcast<u32>(h.t), bitcast<u32>(lo), bitcast<u32>(hi),
        bitcast<u32>(h.barycentrics.x), bitcast<u32>(h.barycentrics.y),
        bitcast<u32>(o.x), bitcast<u32>(o.y), bitcast<u32>(o.z),
        bitcast<u32>(d.x), bitcast<u32>(d.y), bitcast<u32>(d.z),
        bitcast<u32>(a.x), bitcast<u32>(a.y), bitcast<u32>(a.z),
        bitcast<u32>(b.x), bitcast<u32>(b.y), bitcast<u32>(b.z),
        bitcast<u32>(c.x), bitcast<u32>(c.y), bitcast<u32>(c.z),
        select(0u, 1u, h.front_face), first);
    for (var i = 0u; i < 31u; i++) {{
        atomicStore(&lc.projected_tail[at + 1u + i], record[i]);
    }}
}}
"#, offset = WORDS + CORNERS / 4));
}

pub(super) fn split(extra: &[u8]) -> Result<(&[u8], &[u8])> {
    let size = bytes() as usize;
    ensure!(
        extra.len() == size + CORNERS,
        "Incomplete Lumen observation tail"
    );
    Ok(extra.split_at(size))
}

pub(super) fn report(data: &[u8]) -> Result<Value> {
    ensure!(data.len() == BYTES, "Incomplete projected hit evidence");
    let w: [u32; WORDS] = bytemuck::pod_read_unaligned(data);
    if w[0] == 0 {
        ensure!(w[1..].iter().all(|&x| x == 0), "Stale projected hit");
        return Ok(
            json!({"hits":0, "sample":null, "reason":"no projected static ray hit recorded"}),
        );
    }
    let layer = w[3] as i32;
    ensure!(
        w[1] == LANDMARK
            && matches!(layer, -1 | GEOMETRIC)
            && w[6] < crate::rt_scene::MAX_INSTANCES
            && w[7] < crate::rt_scene::RT_DYN_BIT
            && w[30] <= 1
            && w[9].checked_mul(3).and_then(|n| w[4].checked_add(n)) == Some(w[31]),
        "Invalid static projected hit identity"
    );
    let f = |i: usize| f32::from_bits(w[i]);
    let v = |i: usize| Vec3::new(f(i), f(i + 1), f(i + 2));
    let [t, lo, hi, u, b] = [10, 11, 12, 13, 14].map(f);
    let [origin, direction, p, q, r] = [15, 18, 21, 24, 27].map(v);
    ensure!(
        (10..30).all(|i| f(i).is_finite())
            && 0. <= lo
            && lo <= t
            && t <= hi
            && u >= -1e-5
            && b >= -1e-5
            && u + b <= 1.00001
            && direction.length_squared() > 0.
            && (q - p).cross(r - p).length_squared() > 0.,
        "Invalid projected ray or triangle"
    );
    let hit = origin + direction * t;
    let point = p + u * (q - p) + b * (r - p);
    let error = (point - hit).abs().max_element();
    let scale = origin
        .abs()
        .max(hit.abs())
        .max((direction * t).abs())
        .max_element();
    ensure!(
        hit.is_finite() && point.is_finite() && error <= 1e-4 + 8. * f32::EPSILON * scale,
        "Projected triangle and hardware hit disagree"
    );
    Ok(json!({
        "hits":w[0], "reason":null,
        "scope":"Committed static Lumen query intersections before shading. One sampled triangle, no camera visibility or shadow attribution.",
        "sample":{
            "kind":w[1], "material":w[2], "material_layer":layer, "first_index":w[4], "base_vertex":w[5],
            "tlas_slot":w[6], "custom":w[7], "geometry":w[8], "primitive":w[9], "triangle_first":w[31],
            "t":t, "t_min":lo, "t_max":hi, "barycentrics":[u,b], "front_face":w[30] != 0,
            "origin":origin.to_array(), "direction":direction.to_array(), "hit":hit.to_array(),
            "triangle":[p.to_array(),q.to_array(),r.to_array()], "max_axis_error_m":error,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt_scene::lumen_evidence::far::observing;
    use crate::{look, rt_gi};
    use wgpu::naga;

    const ARGS: &[&str] = &[
        "--clip",
        "--cluster-view",
        "--park-aaa-assets",
        "--gi-contact",
        "--probe-spatial-filter",
        "--ray-waves",
    ];

    fn sample(layer: i32) -> [u32; WORDS] {
        let mut w = [0; WORDS];
        w[..10].copy_from_slice(&[11, LANDMARK, 8, layer as u32, 60, 22, 2, 5, 512, 6]);
        w[10..30].copy_from_slice(
            &[
                2., 0.01, 5., 0.25, 0.25, -5000.75, 92., 1112.25, 0., -1., 0., -5001., 90., 1112.,
                -5000., 90., 1112., -5001., 90., 1113.,
            ]
            .map(f32::to_bits),
        );
        w[31] = 78;
        w
    }

    #[test]
    fn lumen_projected_hits_require_the_same_ray_and_triangle() {
        for layer in [GEOMETRIC, -1] {
            let raw = sample(layer);
            let data = report(bytemuck::bytes_of(&raw)).unwrap();
            assert_eq!(data["hits"], 11);
            assert_eq!(data["sample"]["geometry"], 512);
            assert_eq!(data["sample"]["material_layer"], layer);
            assert_eq!(data["sample"]["max_axis_error_m"], 0.);
            for (field, bad) in [
                (0, 0),
                (1, 4),
                (3, 2),
                (6, crate::rt_scene::MAX_INSTANCES),
                (7, crate::rt_scene::RT_DYN_BIT),
                (9, u32::MAX),
                (10, 1.99f32.to_bits()),
                (13, f32::NAN.to_bits()),
                (14, 0.9f32.to_bits()),
                (31, 79),
            ] {
                let mut broken = raw;
                broken[field] = bad;
                assert!(
                    report(bytemuck::bytes_of(&broken)).is_err(),
                    "field {field}"
                );
            }
        }
        assert!(report(&[0; BYTES]).unwrap()["sample"].is_null());
        assert!(report(&[0; BYTES - 4]).is_err());
    }

    #[test]
    fn lumen_projected_hits_share_the_contact_copy_only_for_requested_clips() {
        observing(|| {
            for args in [
                &ARGS[1..],
                &ARGS[..3],
                &["--clip", "--gi-contact", "--cluster-view"][..],
            ] {
                rt_gi::with_process_args(args, || {
                    assert_eq!(bytes(), 0);
                    assert!(split(&[0; CORNERS]).unwrap().0.is_empty());
                });
            }
            rt_gi::with_process_args(ARGS, || {
                assert_eq!(bytes() as usize, BYTES);
                let mut both = [0; CORNERS + BYTES];
                both[BYTES..].fill(7);
                let (hit, corners) = split(&both).unwrap();
                assert_eq!(hit, &[0; BYTES]);
                assert_eq!(corners, &[7; CORNERS]);
                assert!(split(&both[..both.len() - 4]).is_err());
            });
        });
    }

    fn validate(source: &str, radio: bool) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        rt_gi::lumen::scene::assert_corner_layout(source, radio);
    }

    #[test]
    fn lumen_projected_hits_validate_native_and_split_ray_layouts() {
        let features = look::ShaderFeatures {
            rt_gi: true,
            light_field: true,
            ..look::ShaderFeatures::NONE
        };
        observing(|| {
            rt_gi::with_process_args(ARGS, || {
                look::with_shader_features(features, || {
                    rt_gi::with_lumen_surface_cache(true, || {
                        rt_gi::with_lumen_screen_probes(true, || {
                            for radio in [false, true] {
                                rt_gi::with_lumen_radiosity(radio, || {
                                    let source = rt_gi::lumen_source(true, false);
                                    validate(&source, radio);
                                    validate(
                                        &rt_gi::lumen::waves::probe_rays(&source, false),
                                        radio,
                                    );
                                    validate(&rt_gi::lumen_source(false, false), radio);
                                });
                            }
                        })
                    });
                })
            })
        });
    }
}
