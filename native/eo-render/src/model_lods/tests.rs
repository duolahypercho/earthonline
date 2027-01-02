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

#[test]
fn model_lods_sun_page_bounds_respect_the_cascade_and_allocated_interior() {
    use crate::virtual_shadow::model_shadow_texels;

    let cascades = [0.025, 0.070, 0.15];
    let old = 6.0_f32 / 760.0;
    assert_eq!(model_shadow_texels(cascades, None), [old, 0.070, 0.15]);
    for (side, interior) in [(2048, 504.), (3072, 760.), (4096, 1016.)] {
        for (clip, span) in [(false, 6.), (true, 1.5)] {
            let pages = Some((side / 4, clip));
            let expected = old.min(span / interior);
            assert_eq!(model_shadow_texels(cascades, pages), [expected, 0.070, 0.15]);
            let finer = [0.001, 0.070, 0.15];
            assert_eq!(model_shadow_texels(finer, pages), finer);
        }
    }
}

#[test]
fn model_lods_sun_page_rejects_an_over_limit_measured_model_level() {
    use crate::virtual_shadow::model_shadow_texels;
    use crate::wgsl_cpu::{Shader, V};

    // Cook the same opaque model ranges as the renderer. Exercise the
    // actual WGSL picker at a limit of one texel, including a level that
    // fits C0 but would shift the finest clipmap by more than one texel.
    let mut c = City::default();
    for radius in [0.03, 0.06, 0.15, 0.3] {
        ball(&mut c, ObjectKind::Model, PLAIN, [0.; 3], radius, 48);
    }
    let plan = plan(&c.objects, &c.vertices, &c.indices, &materials(), c.indices.len() as u32);
    let wgsl = shader(SHADOW_BINDING);
    let shader = Shader::new(wgpu::naga::front::wgsl::parse_str(&wgsl).unwrap());
    shader.store(&shader.global("ml"), V::L(plan.words.iter().copied().map(V::U).collect()));
    let texels = [0.025, 0.070, 0.15];
    let ordinary = model_shadow_texels(texels, None)[0];
    let finest = model_shadow_texels(texels, Some((4096 / 4, true)))[0];
    let mut changed = false;
    for (i, o) in c.objects.iter().enumerate() {
        let row = shader.call("ml_row", vec![V::U(i as u32), V::U(o.first_index), V::U(o.index_count)]).unwrap().u();
        assert_ne!(row, 0, "no model levels for caster {i}");
        let pick = |limit| {
            let chosen = shader.call("ml_pick", vec![V::U(row), V::F(limit), V::U(o.first_index), V::U(o.index_count)]).unwrap();
            let (first, count) = (chosen.list()[0].u(), chosen.list()[1].u());
            if (first, count) == (o.first_index, o.index_count) {
                return (count, 0.);
            }
            let words = &plan.words[row as usize..][..ROW];
            let k = (0..LEVELS).find(|&k| (words[2 + k], words[2 + LEVELS + k]) == (first, count)).unwrap();
            (count, f32::from_bits(words[2 + 2 * LEVELS + k]))
        };
        let (old_count, old_error) = pick(ordinary);
        let (new_count, new_error) = pick(finest);
        assert!(old_error <= ordinary && new_error <= finest);
        if old_error > finest {
            assert!(new_count > old_count, "caster {i} did not switch to a finer mesh");
            changed = true;
        }
    }
    assert!(changed, "no measured level distinguished the two shadow limits");
}

#[test]
fn model_lods_of_a_streamed_mesh_are_the_citys_own() {
    let mut c = City::default();
    ball(&mut c, ObjectKind::Model, PLAIN, [0.0; 3], 0.15, 48);
    ball(&mut c, ObjectKind::Model, CUTOUT, [1.0; 3], 0.15, 48); // holes: the full mesh
    let p = plan(&c.objects, &c.vertices, &c.indices, &materials(), 0);
    let streamed = levels(&c.objects, &c.vertices, &c.indices, &materials());
    assert!(streamed[1].is_none());
    let mut at = 0;
    let ranges: Ranges = std::array::from_fn(|k| {
        let l = &streamed[0].as_ref().unwrap()[k];
        let count = l.indices.len();
        let (first, stored) = (p.words[HEAD + 2 + k] as usize, p.words[HEAD + 2 + LEVELS + k] as usize);
        assert_eq!(&p.indices[first..first + stored], &l.indices[..], "level {k}");
        at += count;
        (if count == 0 { first } else { at - count } as u32, count as u32, l.error_m)
    });
    assert_eq!(row(c.objects[0].first_index, c.objects[0].index_count, &ranges)[..], p.words[HEAD..HEAD + ROW]);
    assert_eq!(row(5, 300, &Ranges::default()), [0; ROW], "no level, no row");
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

/// Not a check: what the levels of a recorded city cost and give, on the
/// processor. `EO_LOD_DUMP` is a folder of `pad/nanite/lod2_dump.py`.
#[test]
#[ignore = "requires EO_LOD_DUMP, a recorded city dumped by pad/nanite/lod2_dump.py"]
fn model_lods_measure_a_recorded_city() {
    let dir = std::path::PathBuf::from(std::env::var("EO_LOD_DUMP").unwrap());
    let load = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let objects: Vec<GpuObject> = bytemuck::pod_collect_to_vec(&load("objects.bin"));
    let vertices: Vec<Vertex> = bytemuck::pod_collect_to_vec(&load("vertices.bin"));
    let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&load("indices.bin"));
    let materials: Vec<GpuMaterial> = bytemuck::pod_collect_to_vec(&load("materials.bin"));
    let record: Value = serde_json::from_slice(&load("f1-market.json")).unwrap();
    let floats = |v: &Value| v.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<_>>();
    let (vp, eye) = (Mat4::from_cols_slice(&floats(&record["vp"])), Vec3::from_slice(&floats(&record["eye"])));
    let view: Vec<usize> = record["view"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let shadow: Vec<(usize, f32)> =
        record["shadow"].as_array().unwrap().iter().map(|v| (v[0].as_u64().unwrap() as usize, v[1].as_f64().unwrap() as f32)).collect();
    // pixels of one metre at one metre, at 1080 lines
    let focal = Vec3::new(vp.x_axis.y, vp.y_axis.y, vp.z_axis.y).length() * 540.0;
    println!("threads {}, focal {focal:.0} px", std::thread::available_parallelism().unwrap().get());
    let cache = dir.join("cache");
    let _ = std::fs::remove_dir_all(&cache);
    for lock in [false, true] {
        set_cache_dir(lock.then(|| cache.clone()));
        let start = std::time::Instant::now();
        let p = plan_with(&objects, &vertices, &indices, &materials, 0, lock);
        let cold = start.elapsed().as_secs_f64();
        let warm = lock.then(|| {
            let start = std::time::Instant::now();
            let again = plan_with(&objects, &vertices, &indices, &materials, 0, lock);
            assert!(again.indices == p.indices && again.words == p.words, "the cache gives another table");
            start.elapsed().as_secs_f64()
        });
        // an object's triangles and error when `allowed` metres may be taken
        let pick = |i: usize, allowed: f32| -> (u32, f32) {
            let mut out = (objects[i].index_count / 3, 0.0);
            if let Some(row) = p.words.get(HEAD + i * ROW..HEAD + (i + 1) * ROW).filter(|r| r[1] == objects[i].index_count) {
                for k in 0..LEVELS {
                    let (count, error) = (row[2 + LEVELS + k], f32::from_bits(row[2 + 2 * LEVELS + k]));
                    if count != 0 && error <= allowed {
                        out = (count / 3, error);
                    }
                }
            }
            out
        };
        println!("\nborders {}: {:?}", if lock { "locked" } else { "free" }, p.kept);
        println!("  build {cold:.2} s, from the cache {warm:?} s; indices {:.2} MB, table {:.2} MB", p.indices.len() as f64 * 4.0 / 1e6, p.words.len() as f64 * 4.0 / 1e6);
        for q in [4u32, 2, 1] {
            let k = view_word(q, 1080);
            let total: u64 = view
                .iter()
                .map(|&i| {
                    let o = &objects[i];
                    let allowed = view_allowed(k, vp, eye, Vec3::from(o.min), Vec3::from(o.max));
                    u64::from(allowed.map_or(o.index_count / 3, |a| pick(i, a).0))
                })
                .sum();
            println!("  view at {} px: {total} triangles", q as f32 * 0.25);
        }
        for q in [4u32, 2, 1] {
            let total: u64 = shadow.iter().map(|&(i, texel)| u64::from(pick(i, texel * q as f32 * 0.25).0)).sum();
            println!("  shadows at {} texel: {total} triangles", q as f32 * 0.25);
        }
        println!(
            "  today: view {}, shadows {}",
            view.iter().map(|&i| u64::from(objects[i].index_count / 3)).sum::<u64>(),
            shadow.iter().map(|&(i, _)| u64::from(objects[i].index_count / 3)).sum::<u64>()
        );
        if !lock {
            continue;
        }
        // the coarse surface under a ray that starts on it and meets the full one
        for d in [5.0f32, 15.0, 40.0] {
            for q in [4u32, 2, 1] {
                // on the view axis, where the camera allows the most
                let allowed = q as f32 * 0.25 * d / focal;
                let mut errors: Vec<f32> =
                    (0..objects.len()).filter(|&i| objects[i].kind == ObjectKind::Model as u32).map(|i| pick(i, allowed).1).filter(|&e| e > 0.0).collect();
                errors.sort_by(f32::total_cmp);
                let at = |f: f64| errors.get(((errors.len() as f64 - 1.0) * f) as usize).map_or(0.0, |e| e * 1000.0);
                println!(
                    "  {d} m, {} px: allowed {:.1} mm, {} objects coarse, their error median {:.1} p99 {:.1} most {:.1} mm",
                    q as f32 * 0.25, allowed * 1000.0, errors.len(), at(0.5), at(0.99), at(1.0)
                );
            }
        }
    }
    set_cache_dir(None);
}

/// The recorded market's panes (`pad/small/export_panes.py` writes them): what the glass levels
/// are, and the fragment invocations the frame's plain glass would have at each limit, counted on
/// the processor (2x2 quads, both faces, the recorded opaque depth; triangles behind the eye left
/// out).
#[test]
#[ignore = "requires the recorded market panes (pad/small/export_panes.py)"]
fn model_lods_market_glass_levels_and_invocations() {
    let dir = std::env::var("HOME").unwrap() + "/Code/earth/engine10/pad/small/";
    let data = std::fs::read(dir.clone() + "market_panes.bin").expect("run pad/small/export_panes.py");
    let view = std::fs::read(dir + "market_view.bin").unwrap();
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    let (n, vertex_count, index_count) = (word(0), word(4), word(8));
    let eye = Vec3::from([12, 16, 20].map(|at| f32::from_le_bytes(data[at..at + 4].try_into().unwrap())));
    let mut at = 24;
    let mut take = |bytes: usize| {
        at += bytes;
        data[at - bytes..at].to_vec()
    };
    let mut objects: Vec<GpuObject> = bytemuck::pod_collect_to_vec(&take(n * size_of::<GpuObject>()));
    let vertices: Vec<Vertex> = bytemuck::pod_collect_to_vec(&take(vertex_count * size_of::<Vertex>()));
    let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&take(index_count * 4));
    let materials: Vec<GpuMaterial> = bytemuck::pod_collect_to_vec(&take(n * size_of::<GpuMaterial>()));
    objects.iter_mut().enumerate().for_each(|(i, o)| o.material = i as u32);

    let start = std::time::Instant::now();
    let p = plan(&objects, &vertices, &indices, &materials, indices.len() as u32);
    println!("{n} panes: {:?}, {} level indices, built in {:?}", p.kept, p.indices.len(), start.elapsed());

    let vp = Mat4::from_cols_slice(&bytemuck::pod_collect_to_vec::<u8, f32>(&view[..64]));
    let depth: Vec<f32> = bytemuck::pod_collect_to_vec(&view[64..]);
    let (w, h) = (1920i32, 1080i32);
    let fwd = Vec3::new(vp.x_axis.w, vp.y_axis.w, vp.z_axis.w);
    let focal = Vec3::new(vp.x_axis.y, vp.y_axis.y, vp.z_axis.y).length();
    let row = |i: usize| (HEAD + (i + 1) * ROW <= p.words.len()).then(|| &p.words[HEAD + i * ROW..][..ROW]).filter(|r| r[1] != 0);
    // the walls, one mesh of each size
    let mut walls: std::collections::BTreeMap<u32, f32> = Default::default();
    for (i, o) in objects.iter().enumerate() {
        if row(i).is_some() && !walls.contains_key(&o.index_count) {
            if let Ok((m, _)) = mesh(o, &vertices, &indices, &materials, true) {
                walls.insert(o.index_count, eo_props::model_lods::wall_m(&m));
            }
        }
    }
    let mut thick: Vec<f32> = walls.values().copied().filter(|w| w.is_finite()).collect();
    thick.sort_by(f32::total_cmp);
    println!("walls of {} mesh sizes: {} with a wall, thinnest {:?} m, median {:?} m", walls.len(), thick.len(), thick.first(), thick.get(thick.len() / 2));
    for k in 0..LEVELS {
        let errors: Vec<f32> = (0..n).filter_map(row).filter(|r| r[2 + LEVELS + k] != 0).map(|r| f32::from_bits(r[2 + 2 * LEVELS + k])).collect();
        let tris: u64 = (0..n).filter_map(row).map(|r| u64::from(r[2 + LEVELS + k]) / 3).sum();
        println!("level {}: {} objects, {tris} triangles, largest error {:.4} m", k + 1, errors.len(), errors.iter().copied().fold(0.0, f32::max));
    }
    for quarters in [0u32, 4, 2] {
        let limit = view_word(quarters, h as u32);
        let (mut quads, mut fine_quads, mut triangles, mut by_level) = (0u64, 0u64, 0u64, [0u32; LEVELS + 1]);
        let mut seen: Vec<(i32, i32)> = vec![];
        for (i, o) in objects.iter().enumerate() {
            if !glass(o, &materials) {
                continue;
            }
            let (mut first, mut count, mut level) = (o.first_index, o.index_count, 0);
            // model_lods_view.wgsl `ml_view`
            let rel = (Vec3::from(o.min) + Vec3::from(o.max)) * 0.5 - eye;
            let r = (Vec3::from(o.max) - Vec3::from(o.min)).length() * 0.5;
            let z = rel.dot(fwd) - r;
            if let Some(row) = row(i).filter(|_| limit > 0.0 && z > 0.0) {
                let allowed = limit * z * (z / (rel.length() + r)) / focal;
                for k in 0..LEVELS {
                    if row[2 + LEVELS + k] != 0 && f32::from_bits(row[2 + 2 * LEVELS + k]) <= allowed {
                        (first, count, level) = (row[2 + k], row[2 + LEVELS + k], k + 1);
                    }
                }
            }
            by_level[level] += 1;
            let range = if level == 0 { &indices[first as usize..][..count as usize] } else { &p.indices[(first as usize - indices.len())..][..count as usize] };
            let fine = o.index_count >= 300;
            for t in range.chunks_exact(3) {
                triangles += 1;
                let clip = [0, 1, 2].map(|k| vp * Vec3::from(vertices[(o.base_vertex as i64 + i64::from(t[k])) as usize].pos).extend(1.0));
                if clip.iter().any(|c| c.w <= 0.05) {
                    continue;
                }
                let s = clip.map(|c| [(c.x / c.w * 0.5 + 0.5) * w as f32, (0.5 - c.y / c.w * 0.5) * h as f32, c.z / c.w]);
                let edge = |a: usize, b: usize, x: f32, y: f32| (s[b][0] - s[a][0]) * (y - s[a][1]) - (s[b][1] - s[a][1]) * (x - s[a][0]);
                let area = edge(0, 1, s[2][0], s[2][1]);
                if area == 0.0 {
                    continue;
                }
                let lo = |k: usize, max: i32| ((s[0][k].min(s[1][k]).min(s[2][k]) - 0.5).ceil() as i32).clamp(0, max);
                let hi = |k: usize, max: i32| ((s[0][k].max(s[1][k]).max(s[2][k]) - 0.5).floor() as i32 + 1).clamp(0, max);
                seen.clear();
                for y in lo(1, h)..hi(1, h) {
                    for x in lo(0, w)..hi(0, w) {
                        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                        let b = [edge(1, 2, px, py) / area, edge(2, 0, px, py) / area, edge(0, 1, px, py) / area];
                        if b.iter().all(|&v| v >= 0.0) && b[0] * s[0][2] + b[1] * s[1][2] + b[2] * s[2][2] >= depth[(y * w + x) as usize] && !seen.contains(&(x / 2, y / 2)) {
                            seen.push((x / 2, y / 2));
                        }
                    }
                }
                quads += seen.len() as u64;
                fine_quads += if fine { seen.len() as u64 } else { 0 };
            }
        }
        println!("limit {} px: {} invocations ({} in meshes of 100 triangles or more), {triangles} triangles, objects by level {by_level:?}", quarters as f32 / 4.0, quads * 4, fine_quads * 4);
    }
}
