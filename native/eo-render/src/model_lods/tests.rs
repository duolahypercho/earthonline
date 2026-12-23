use super::*;
use crate::city_bins::gpu_tests::{City, materials};
use glam::{Mat4, Vec3, Vec4};

/// A closed ball as one object of `kind` with the material `material`.
pub(super) fn ball<'a>(c: &'a mut City, kind: ObjectKind, material: u32, centre: [f32; 3], r: f32, segments: u32) -> &'a mut GpuObject {
    let (base, first) = (c.vertices.len(), c.indices.len());
    let centre = Vec3::from(centre);
    let rings = segments / 2;
    let mut push = |n: Vec3| {
        let b = (n * 127.0).round().to_array().map(|v| v as i8 as u8);
        c.vertices.push(Vertex { pos: (centre + n * r).to_array(), normal: u32::from_le_bytes([b[0], b[1], b[2], 0]), color: 0xff80_c080 });
    };
    push(Vec3::Y);
    for i in 1..rings {
        let phi = i as f32 / rings as f32 * std::f32::consts::PI;
        for s in 0..segments {
            let t = s as f32 / segments as f32 * std::f32::consts::TAU;
            push(Vec3::new(phi.sin() * t.cos(), phi.cos(), phi.sin() * t.sin()));
        }
    }
    push(-Vec3::Y);
    let last = (c.vertices.len() - base) as u32 - 1;
    let at = |i: u32, s: u32| 1 + (i - 1) * segments + s % segments;
    for s in 0..segments {
        c.indices.extend([0, at(1, s + 1), at(1, s)]);
        c.indices.extend([last, at(rings - 1, s), at(rings - 1, s + 1)]);
        for i in 1..rings - 1 {
            c.indices.extend([at(i, s), at(i, s + 1), at(i + 1, s), at(i, s + 1), at(i + 1, s + 1), at(i + 1, s)]);
        }
    }
    let count = (c.indices.len() - first) as u32;
    let mut o = GpuObject::new(kind, (centre - r).to_array(), (centre + r).to_array(), first as u32, count, base as i32);
    o.material = material;
    c.objects.push(o);
    c.objects.last_mut().unwrap()
}

const PLAIN: u32 = 7;
const CUTOUT: u32 = 2;

#[test]
fn model_lods_rows_only_for_still_opaque_models_and_their_own_vertices() {
    let mut c = City::default();
    ball(&mut c, ObjectKind::Model, PLAIN, [0.0; 3], 0.15, 48); // 0
    ball(&mut c, ObjectKind::Model, CUTOUT, [1.0; 3], 0.15, 48); // holes
    ball(&mut c, ObjectKind::Kit, PLAIN, [2.0; 3], 0.15, 48); // another kind
    ball(&mut c, ObjectKind::Model, PLAIN, [3.0; 3], 0.15, 48).lod_role = scene::LOD_AUTHORED_DETAIL;
    ball(&mut c, ObjectKind::Model, PLAIN, [4.0; 3], 0.15, 8); // too few triangles
    let moving = ball(&mut c, ObjectKind::Model, PLAIN, [5.0; 3], 0.15, 48).base_vertex as usize;
    c.vertices[moving + 3].normal |= 26 << 24; // an escalator step
    ball(&mut c, ObjectKind::Model, PLAIN, [6.0; 3], 0.15, 48); // 6
    let before = (c.objects.clone(), c.indices.clone());

    let base = 1000 + c.indices.len() as u32;
    let p = plan(&c.objects, &c.vertices, &c.indices, &materials(), base);
    assert_eq!((c.objects.clone(), c.indices.clone()), before, "the city's own tables are not written");
    assert_eq!(p.kept, Kept { objects: 2, with_levels: 2, uv_pairs: 0, shapes: 1 });
    assert_eq!(p.words.len(), HEAD + 7 * ROW);
    assert!(p.words[..HEAD].iter().all(|&w| w == 0), "no limit until a frame sets one");
    for i in 0..7 {
        let row = &p.words[HEAD + i * ROW..][..ROW];
        if i != 0 && i != 6 {
            assert!(row.iter().all(|&w| w == 0), "object {i} has a row");
            continue;
        }
        let o = &c.objects[i];
        assert_eq!(&row[..2], &[o.first_index, o.index_count]);
        let own: std::collections::HashSet<u32> = c.indices[o.first_index as usize..][..o.index_count as usize].iter().copied().collect();
        let mut kept = (o.index_count, 0.0f32);
        for k in 0..LEVELS {
            let (first, count, error) = (row[2 + k], row[2 + LEVELS + k], f32::from_bits(row[2 + 2 * LEVELS + k]));
            if count == 0 {
                continue;
            }
            assert!(count < kept.0 && error >= kept.1 && first >= base);
            let at = (first - base) as usize;
            assert!(p.indices[at..at + count as usize].iter().all(|i| own.contains(i)));
            kept = (count, error);
        }
        assert!(kept.0 < o.index_count, "a level");
    }
    let again = plan(&c.objects, &c.vertices, &c.indices, &materials(), base);
    assert_eq!((again.words, again.indices), (p.words, p.indices));
}

/// `ml_view`'s allowed error (model_lods_view.wgsl), line for line.
fn view_allowed(k: f32, vp: Mat4, eye: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let fwd = Vec3::new(vp.x_axis.w, vp.y_axis.w, vp.z_axis.w);
    let focal = Vec3::new(vp.x_axis.y, vp.y_axis.y, vp.z_axis.y).length();
    let rel = (min + max) * 0.5 - eye;
    let r = (max - min).length() * 0.5;
    let z = rel.dot(fwd) - r;
    (z > 0.0).then(|| k * z * (z / (rel.length() + r)) / focal)
}

#[test]
fn model_lods_the_chosen_error_stays_under_the_limit_on_screen() {
    let text = crate::wgsl!("../model_lods_view.wgsl");
    for line in [
        "let fwd = vec3<f32>(vp[0].w, vp[1].w, vp[2].w);",
        "let focal = length(vec3<f32>(vp[0].y, vp[1].y, vp[2].y));",
        "let z = dot(rel, fwd) - r;",
        "let allowed = k * z * (z / (length(rel) + r)) / focal;",
    ] {
        assert!(text.contains(line), "the shader changed: {line}");
    }
    let (w, h) = (1920.0f32, 1080.0f32);
    let mut seed = 7u32;
    let mut draw = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let (mut checked, mut worst) = (0, 0.0f32);
    for _ in 0..4000 {
        let eye = Vec3::new(draw(), draw(), draw()) * 20.0 - 10.0;
        let dir = (Vec3::new(draw(), draw() * 0.4 + 0.3, draw()) - 0.5).normalize();
        let fov = 0.5 + draw() * 1.0;
        let mut cam = crate::camera::Camera::new(eye, dir.x.atan2(-dir.z), dir.y.asin(), w / h);
        cam.fov_y_deg = fov.to_degrees();
        let (vp, dir) = (cam.view_proj(), cam.forward());
        let q = [1u32, 2, 4][(draw() * 3.0) as usize % 3];
        let centre = eye + (dir + (Vec3::new(draw(), draw(), draw()) - 0.5) * 1.2) * (0.3 + draw() * draw() * 80.0);
        let r = 0.02 + draw() * 0.5;
        let half = Vec3::splat(r / 3.0f32.sqrt());
        let Some(allowed) = view_allowed(view_word(q, h as u32), vp, eye, centre - half, centre + half) else { continue };
        let pixel = |p: Vec3| {
            let c: Vec4 = vp * p.extend(1.0);
            (c.w > 0.0).then(|| (c.truncate().truncate() / c.w) * glam::Vec2::new(w, h) * 0.5)
        };
        // by brute force: points of the sphere, each moved by the allowed error every way
        for _ in 0..16 {
            let p = centre + (Vec3::new(draw(), draw(), draw()) - 0.5).normalize_or_zero() * r * draw();
            let Some(a) = pixel(p) else { continue };
            if a.x.abs() > w * 0.5 || a.y.abs() > h * 0.5 {
                continue;
            }
            for _ in 0..16 {
                let d = (Vec3::new(draw(), draw(), draw()) - 0.5).normalize_or_zero();
                let moved = pixel(p + d * allowed).unwrap();
                worst = worst.max((moved - a).length() / (q as f32 * 0.25));
                checked += 1;
            }
        }
    }
    println!("{checked} moves, the worst {worst:.3} of the limit");
    assert!(checked > 50_000);
    assert!(worst <= 1.01, "{worst}");
    assert!(worst > 0.3, "the bound is uselessly slack: {worst}");
}

#[test]
fn model_lods_off_is_the_old_text_and_on_validates() {
    let validate = |src: &str| {
        let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    };
    for paged in [false, true] {
        let old = format!(
            "{}\n{}{}{}{}",
            crate::cluster_draw::cull_source(crate::wgsl!("../cull.wgsl"), true, paged),
            crate::occlusion::OCCLUSION_WGSL,
            crate::landmarks::cull_constants_wgsl(),
            crate::hlod::cull_constants_wgsl(),
            crate::CityClasses::cull_wgsl()
        );
        for old in [old.clone(), crate::city_counts::source(old, true)] {
            assert_eq!(cull_source(old.clone(), false), old);
            validate(&cull_source(old, true));
        }
    }
    let old = crate::wgsl!("../look_shadow_cull.wgsl").to_string();
    assert_eq!(shadow_source(old.clone(), false), old);
    validate(&shadow_source(old, true));
}

#[test]
fn model_lods_texture_coordinates_are_read_as_halves() {
    for v in [0.0f32, 0.5, 1.0, -2.25, 0.000_1, 1000.0] {
        let packed = crate::authored::pack_uv0_f16([v, v]);
        assert!((half_to_f32(packed & 0xffff) - v).abs() <= v.abs() * 0.001 + 1e-6, "{v}");
    }
}
