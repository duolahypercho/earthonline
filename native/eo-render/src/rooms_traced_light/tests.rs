use super::*;
use crate::look::{ShaderFeatures, with_shader_features};

fn room() -> ShaderFeatures {
    ShaderFeatures {
        rt_gi: true, rt_reflect: true, surface_lighting: true, dynamic_lighting: true, source_lighting: true,
        interior_volumes: true, interior_pbr: true, supermarket: true, light_field: true, radiance_cache: true,
        phys_sky: true, house_cycles_pbr: true, physical_materials: true, rt_refine: true,
        ..ShaderFeatures::NONE
    }
}

fn features() -> Vec<(String, ShaderFeatures)> {
    let mut out = vec![];
    for volumes in [false, true] {
        for enclosed_light in [false, true] {
            out.push((format!("volumes {volumes}, enclosed {enclosed_light}"), ShaderFeatures {
                interior_volumes: volumes, house_cycles_pbr: volumes, interior_pbr: volumes, supermarket: volumes,
                enclosed_light, ..room()
            }));
        }
    }
    out
}

/// The gather, the reflections (with the gather's cells) and the world's probes.
fn texts() -> [String; 3] {
    let mirror = crate::one_light_cache::with_launched(|| crate::rt_reflect::reads_cells(&crate::rt_reflect::composed(false, "")));
    [crate::rt_gi::shader_source(), mirror, crate::radiance_cache::shader_source()]
}

#[test]
fn rooms_traced_light_off_leaves_every_text_as_it_was() {
    for (name, f) in features() {
        with_shader_features(f, || {
            let off = with(false, texts);
            for text in &off {
                assert!(!text.contains("rtl_"), "{name}: the switch's code with the switch off");
            }
            let on = with(true, texts);
            for (i, text) in on.iter().enumerate() {
                assert_eq!(text != &off[i], f.interior_volumes_active(), "{name}: text {i}");
            }
            assert_eq!((with(false, bits), with(true, bits)), (0, ALL));
        });
    }
}

#[test]
fn rooms_traced_light_reaches_each_kind_of_ray() {
    with_shader_features(room(), || {
        let [gather, mirror, probes] = with(true, texts);
        for text in [&gather, &mirror] {
            assert_eq!(text.matches(" * sky_cut * rtl_fixed();").count(), 1);
            assert!(text.contains("rtl_on(select(4u, 1u, RT_PASS_GI))"));
        }
        // the world's probes gather, though they light their hits as a mirror does
        assert!(probes.contains(" * sky_cut * rtl_fixed();") && probes.contains("rtl_on(1u)"));
        // a face in an opening keeps its light from the street: by its ray where the ray's end is known
        assert!(gather.contains("select(1.45, 1.0, rtl_on(2u) && !room_faces_out(world, n))"));
        assert!(!mirror.contains("fn room_way_out(") && !probes.contains("fn room_way_out("));
        assert_eq!(mirror.matches("!rtl_on(8u)").count(), 3);
        assert_eq!(mirror.matches("rtl_on(4u) && rt_iv_eval(p).weight > 0.").count(), 1, "no sky stand-in on a room's face");
        assert_eq!(mirror.matches("rtl_on(4u) && rt_iv_eval(").count(), 2);
    });
}

/// As a running game has them: the lab builds in every edit a toggle may ask for.
#[test]
fn rooms_traced_light_shaders_validate_in_a_lab() {
    crate::lab::with_lab(rooms_traced_light_shaders_validate);
}

#[test]
fn rooms_traced_light_shaders_validate() {
    use wgpu::naga;
    for (name, f) in features() {
        with_shader_features(f, || {
            for (i, text) in with(true, texts).iter().enumerate() {
                let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{name}, text {i}: {}", e.emit_to_string(text)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap_or_else(|e| panic!("{name}, text {i}: {e:?}"));
            }
        });
    }
}

/// `OUT_OF_DOORS` on the processor, for a home's one volume, x across its front and z behind it.
#[test]
fn a_garage_door_set_back_in_its_front_is_the_streets_and_the_rooms_faces_are_not() {
    let size = [7.0_f64, 13.6];
    let inside = |p: [f64; 2]| (0..2).all(|k| (0.0..=size[k]).contains(&p[k]));
    let way = |p: [f64; 2], d: [f64; 2]| -> (f64, f64) {
        if !inside(p) {
            return (1e9, -1.0);
        }
        let deep: [f64; 2] = std::array::from_fn(|k| if d[k] > 0.0 { size[k] - p[k] } else { p[k] });
        let far: [f64; 2] = std::array::from_fn(|k| deep[k] / d[k].abs().max(1e-4));
        if far[0] < far[1] { (deep[0], far[0]) } else { (deep[1], far[1]) }
    };
    let go = |p: [f64; 2], d: [f64; 2], t: f64| [p[0] + d[0] * t, p[1] + d[1] * t];
    let faces_out = |p, n| {
        let (deep, far) = way(p, n);
        deep < 0.5 && far < 0.7 && way(go(p, n, far + 0.05), n).0 > 1e8
    };
    let left = |p, d, t: f64| {
        let (deep, far) = way(p, d);
        deep < 0.5 && t > far && way(go(p, d, t), d).0 > 1e8
    };
    let door = [3.0, 0.37];
    assert!(faces_out(door, [0.0, -1.0]) && !faces_out(door, [0.0, 1.0]), "its outer face, not its inner");
    let jamb = [1.0, 0.2];
    let ray = [0.6, -0.8];
    assert!(!faces_out(jamb, [1.0, 0.0]) && left(jamb, ray, 6.0) && !left(jamb, ray, 0.2), "the opening's side by its ray");
    // the wall round a window, a side wall by the front and the ceiling's middle are the room's
    let (wall, side) = ([3.0, 0.25], [0.05, 0.4]);
    assert!(!faces_out(wall, [0.0, 1.0]) && !faces_out(side, [1.0, 0.0]) && !faces_out([3.0, 6.0], [0.0, -1.0]));
    // a ray from the side wall that ends on the front wall's own face has not left
    assert!(!left(side, [0.6, -0.8], 0.15 / 0.8));
}

#[test]
fn rooms_traced_light_follows_the_last_switch() {
    let ask = |args: &[&str]| requested(args.iter().copied());
    assert!(!ask(&[]) && ask(&["--rooms-by-traced-light"]));
    assert!(!ask(&["--rooms-by-traced-light", "--no-rooms-by-traced-light"]));
    assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--rooms"));
}

/// Every reader of a volume's fixed light (`ambient_floor`) has to say who removes it under the switch.
#[test]
fn every_reader_of_a_rooms_fixed_light_has_a_rule() {
    // the traced passes: a line that hands the fixed light to a ray carries the rule, or lies
    // behind a miss guard that bit 8 closes
    with_shader_features(room(), || {
        for text in with(true, texts) {
            let lines: Vec<&str> = text.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                let reads = ["iv_rt.ambient", "iv.ambient /", "iv_m.ambient", "iv_tr.ambient"].iter().any(|r| line.contains(r));
                if !reads || line.trim_start().starts_with("//") {
                    continue;
                }
                let guarded = lines[i.saturating_sub(8)..i].iter().any(|l| l.contains("iv_m.seal_sky") && l.contains("!rtl_on(8u)"));
                // (`let fill = ..` of the enclosed form is scaled on its own line)
                assert!(line.contains("rtl_fixed()") || guarded, "no rule for: {line}");
            }
        }
    });
    // the files that read it at all: a new one has to be named here with its rule
    let known = [
        "interior_volumes.wgsl", "look_common.wgsl", "rt_scene.wgsl", "rt_reflect.wgsl", // the traced side, above
        "draw.wgsl", "look_light.wgsl", "agents_draw.wgsl", "people_capsules.wgsl", "people_contact.wgsl",
        "people_hero_common.wgsl", "props_room_light.wgsl", // drawn faces: the composite replaces them
    ];
    let mut dirs = vec![std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "wgsl") {
                let text = std::fs::read_to_string(&path).unwrap();
                let reads = ["ambient_floor", "iv_ambient_floor_of", "iv_rt.ambient", "iv_m.ambient", "iv.ambient /"].iter().any(|r| text.contains(r));
                let name = path.file_name().unwrap().to_str().unwrap().to_owned();
                assert!(!reads || known.contains(&name.as_str()), "{name} reads a room's fixed light and has no rule");
            }
        }
    }
}
