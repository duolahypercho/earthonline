//! (`--muni-lrv4`) The textured rail car's shader branches and traced bodies.
use super::{rail_door_group, rail_door_offset, rail_lrv4};
use crate::brdf::PbrFeatures;
use crate::look::{ShaderFeatures, sf_select, with_shader_features};
use eo_agents::library::Library;
use eo_agents::rail::{CAR, RAIL};
use eo_agents::{AgentMaterial, AgentVertex, CLASS_VEHICLE, GpuMesh, GpuModel, tag};
use eo_assets::extension_atlas::Image;
use eo_assets::material_extensions::MapKind;
use glam::Vec3;

fn validate(label: &str, src: &str) {
    use wgpu::naga::{front::wgsl::parse_str, valid::*};
    let module = parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
}

#[test]
fn rail_lrv4_shaders_validate_with_and_without_maps() {
    let mapped = PbrFeatures(PbrFeatures::SPECULAR | PbrFeatures::MAPS);
    for (pbr, taa_polish) in [(PbrFeatures::default(), true), (mapped, false), (mapped, true)] {
        with_shader_features(ShaderFeatures { pbr, taa_polish, ..ShaderFeatures::NONE }, || {
            let src = [
                super::agents_city_source(), super::people_shading_wgsl(), super::car_wgsl(),
                crate::wgsl!("../agents_types.wgsl").into(), crate::wgsl!("../agents_common.wgsl").into(),
                super::rail_variant(super::draw_source(false), true), sf_select(crate::wgsl!("../sky_velocity.wgsl")),
            ].join("\n");
            assert_eq!(src.contains("let mapped = pbr_record != 0u;"), pbr.maps());
            assert_eq!(src.contains("let mapped = false;"), !pbr.maps());
            assert_eq!(src.contains("struct AgPrevAgent"), taa_polish);
            validate(&format!("maps {} previous pose {taa_polish}", pbr.maps()), &src);
        });
    }
}

/// The shaders repeat the car's dimensions as literals.
#[test]
fn rail_lrv4_shader_motion_matches_the_model() {
    use rail_lrv4::*;
    let src = crate::wgsl!("../agents_common.wgsl");
    let [plain, double, single] = SLIDES;
    let codes = DOOR_PART..DOOR_PART + 2 * SLIDES.len() as u32;
    for line in [
        format!("part < {}u || part > {}u", codes.start, codes.end - 1),
        format!("AG_RAIL_SLIDES: vec3f = vec3f({plain:.2}, {double:.2}, {single:.2});"),
        format!("AG_RAIL_SLIDES[(part - {DOOR_PART}u) / 2u]"),
        format!("((tag >> 16u) & 255u) - {AXLE_PART}u"),
        format!("vec3f(0., {WHEEL_RADIUS}, (f32(axle / 2u) - 1.) * {TRUCK} + select(-{AXLE}, {AXLE}, (axle & 1u) == 1u))"),
    ] {
        assert!(src.contains(&line), "{line}");
    }
    assert_eq!(codes.end, AXLE_PART);
    // The traced leaves follow the same codes: two sides, two directions.
    let mut groups: Vec<_> = codes.clone().flat_map(|part| [-1.3, 1.3].map(|x| {
        let v = AgentVertex { pos: [x, 1., 0.], tag: tag(0, part), ..Default::default() };
        let group = rail_door_group(&v).unwrap();
        let moved = rail_door_offset(group, x.signum());
        let reach = SLIDES[((part - DOOR_PART) / 2) as usize];
        assert_eq!(moved, Vec3::new(x.signum() * 0.064, 0., if part % 2 == 1 { reach } else { -reach }));
        assert_eq!(rail_door_offset(group, -x.signum()), Vec3::ZERO);
        group
    })).collect();
    groups.sort_unstable();
    assert_eq!(groups, (0..4 * SLIDES.len()).collect::<Vec<_>>());
    for part in [0, codes.start - 1, codes.end] {
        assert_eq!(rail_door_group(&AgentVertex { tag: tag(0, part), ..Default::default() }), None);
    }
}

/// The vertex shader's normal is `unpack_rail_normal` written again, and only
/// the car's two codes reach it. (Read as text: no shader runs here.)
#[test]
fn rail_lrv4_shader_reads_the_normal_as_the_cook_packed_it() {
    use rail_lrv4::{NORMAL_IN_JOINTS, NORMAL_IN_UV};
    let src = crate::wgsl!("../agents_draw.wgsl");
    for line in [
        "let q = round(p * 127.0);",
        "let e = (vec2f(rest) - 127.0) / 254.0;",
        "if (a.x >= a.y && a.x >= a.z) {",
        "let v = (q.yz + e) / 127.0;",
        "return vec3f(sign(q.x) * sqrt(max(1.0 - dot(v, v), 0.0)), v);",
        "if (a.y >= a.z) {",
        "let v = (q.xz + e) / 127.0;",
        "return vec3f(v.x, sign(q.y) * sqrt(max(1.0 - dot(v, v), 0.0)), v.y);",
        "let v = (q.xy + e) / 127.0;",
        "return vec3f(v, sign(q.z) * sqrt(max(1.0 - dot(v, v), 0.0)));",
        "nrm = ag_rail_normal(normal.xyz, joints.xy);",
        "nrm = ag_rail_normal(normal.xyz, vec2u(round(uv * 65535.0)));",
    ] {
        assert!(src.contains(line), "{line}");
    }
    // The two thresholds part the two codes from each other and from the rest.
    let snorm = |b: i8| f32::from(b) / 127.;
    assert!(src.contains("if (normal.w > 0.9) {") && src.contains("if (normal.w > 0.996) {"));
    assert!(snorm(NORMAL_IN_JOINTS) > 0.996 && snorm(NORMAL_IN_UV) > 0.9 && snorm(NORMAL_IN_UV) < 0.996 && snorm(113) < 0.9);
    // No road car's refined normal comes near them.
    for i in 0..4000 {
        let y = 1. - (i as f32 + 0.5) / 2000.;
        let (s, c) = (i as f32 * 2.399963).sin_cos();
        let r = (1. - y * y).sqrt();
        assert!(eo_agents::vehicles::pack_normal_fine(Vec3::new(r * c, y, r * s))[3] <= 113);
    }
}

/// Each named material has its row, in order, the row names a real branch, and
/// the traced copy's table repeats its colour, roughness and metal.
#[test]
fn rail_lrv4_every_material_name_has_its_row() {
    let src = crate::wgsl!("../agents_draw.wgsl");
    let (_, table) = src.split_once("const AG_RAIL_LOOKS: ").unwrap();
    let (head, table) = table.split_once("(\n").unwrap();
    let rows: Vec<_> = table.split_once("\n);").unwrap().0.lines().map(|line| {
        let (row, name) = line.trim().split_once("), // ").unwrap();
        let mut fields = row.strip_prefix("AgRailLook(").unwrap().split(',').map(str::trim);
        let [family, rough, metal] = std::array::from_fn(|_| fields.next().unwrap().parse::<f32>().unwrap());
        assert!([0., 3., 7., 10., 11., 12.].contains(&family), "{line}");
        let (_, colour) = row.split_once("pow((vec3f(").expect(line);
        let (colour, rule) = colour.split_once(')').unwrap();
        assert_eq!(rule, "+14.025)/269.025, vec3f(2.4))", "{line}");
        let colour: Vec<u8> = colour.split(',').map(|c| c.trim().trim_end_matches('.').parse().expect(line)).collect();
        // Below this the sRGB curve is a straight line, which the row's rule is not.
        assert!(colour.iter().all(|&c| c >= 11), "{line}");
        (name.split(':').next().unwrap(), (<[u8; 3]>::try_from(colour).unwrap(), rough, metal))
    }).collect();
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), rail_lrv4::LOOKS);
    for ((name, row), rust) in rows.iter().zip(rail_lrv4::PAINT) {
        assert_eq!(*row, rust, "{name}: AG_RAIL_LOOKS and lrv4::PAINT differ");
    }
    assert!(src.contains("(*g).albedo = own_look.colour;"));
    assert_eq!(head, format!("array<AgRailLook, {0}> = array<AgRailLook, {0}>", rows.len()));
    assert!(src.contains(&format!("AG_RAIL_LOOKS[min(u32(family) - 100u, {}u)]", rows.len() - 1)));
}

/// A car after a road vehicle, with one leaf of each kind on both sides. Its
/// first level is a decoy, so the traced body must come from the second.
fn library() -> Library {
    let mut lib = Library::default();
    let image = |srgb, texels: [[u8; 4]; 2]| Image { width: 2, height: 1, srgb, rgba: texels.concat().into() };
    lib.gltf_maps.images = vec![
        image(true, [[255, 0, 0, 255], [0, 128, 0, 255]]),
        image(false, [[255, 128, 0, 255], [255, 64, 255, 255]]),
    ];
    let map = |kind: MapKind, layer: f32| {
        let mut row = AgentMaterial { base: [1., 0., 0., 1.], ..Default::default() };
        row.emissive[3] = kind as u32 as f32;
        row.params[0] = layer;
        row.rough_flatten = -2.; // opaque
        row
    };
    let mut parent = AgentMaterial { base: [1., 0.5, 1., 1.], params: [1., 1., 0., 0.], ..Default::default() };
    parent.emissive[3] = -1.;
    lib.materials = vec![
        AgentMaterial::default(), AgentMaterial { layer: -3, ..Default::default() },
        map(MapKind::BaseColor, 0.), map(MapKind::MetallicRoughness, 1.), parent,
        AgentMaterial { base: [0.2, 0.2, 0.2, 1.], ..Default::default() },
        // Lettering cut out by its map's alpha.
        AgentMaterial::default(), AgentMaterial { layer: -2, ..Default::default() },
        AgentMaterial { rough_flatten: 0.5, ..map(MapKind::BaseColor, 0.) },
        AgentMaterial { emissive: [0., 0., 0., -7.], ..Default::default() },
    ];
    let mut quad = |at: f32, x: f32, material: u32, part: u32, u: f32| {
        let first = lib.vertices.len() as u32;
        for [y, z] in [[0., 0.], [1., 0.], [1., 1.]] {
            lib.vertices.push(AgentVertex {
                pos: [x, y, at + z], normal: [127, 0, 0, 0], tag: tag(material, part),
                joints: u.to_le_bytes(), weights: 0.5f32.to_le_bytes(), ..Default::default()
            });
        }
        lib.indices.extend(first..first + 3);
    };
    quad(0., 1.3, 5, 0, 0.);
    quad(0., 1.3, 4, 0, 1.75);
    quad(0., 1.3, 9, 0, 1.75);
    quad(15., 1.3, 9, 15, 1.75);
    for part in 15..21 {
        quad(part as f32, 1.3, 4, part, 0.25);
        quad(part as f32, -1.3, 4, part, -0.75);
    }
    let count = lib.indices.len() as u32 - 3;
    lib.meshes = vec![GpuMesh { index_count: 3, ..Default::default() }, GpuMesh { first_index: 3, index_count: count, ..Default::default() }];
    let road = GpuModel { meshes: [0; 4], radius: 2., class: CLASS_VEHICLE, ..Default::default() };
    let mut car = GpuModel { meshes: [0, 1, 1, 1], skeleton: RAIL, ..road };
    car.pad[0] = CAR;
    lib.models = vec![road, car];
    lib
}

#[test]
fn rail_lrv4_traced_car_takes_its_second_level_leaves_and_map_colours() {
    let lib = library();
    let (rt, drawn, doors) = super::build_vehicle_rt_library(&lib);
    let rt = rt.unwrap();
    assert_eq!(drawn, [true, true]);
    assert_eq!(doors.len(), 2 * rail_lrv4::SLIDES.len());
    let mut ids: Vec<u32> = rt.models.iter().map(|m| m.model_id).collect();
    assert_eq!(ids.len(), 14);
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 14, "each traced body has its own id");
    for kind in 0..rail_lrv4::SLIDES.len() {
        assert_eq!(doors[2 * kind], None, "a road vehicle has no leaves");
        for (group, id) in doors[2 * kind + 1].unwrap().into_iter().enumerate() {
            let leaf = rt.models.iter().find(|m| Some(m.model_id) == id).unwrap();
            assert_eq!(leaf.vertices[0].pos[0] > 0., group >= 2);
            assert_eq!(leaf.vertices[0].pos[2], (15 + 2 * kind + group % 2) as f32);
        }
    }
    let colour = |id: u32| {
        let m = rt.models.iter().find(|m| m.model_id == id).unwrap();
        assert_eq!(m.vertices.len(), 3);
        m.vertices[0].color.to_le_bytes()
    };
    // Texel times factor, wrapped as the sampler wraps it: green half here...
    assert_eq!(colour(1)[..3], [0, super::lin_to_srgb_u8(0.5 * eo_agents::srgb_to_linear(128. / 255.)), 0]);
    // ... and red half on the leaves, from either side of zero.
    for id in doors[1].unwrap().into_iter().flatten() { assert_eq!(colour(id)[..3], [255, 0, 0]); }
    assert_eq!(colour(0)[..3], [super::lin_to_srgb_u8(0.2); 3], "a road vehicle keeps its factor");
    with_shader_features(ShaderFeatures { surface_lighting: true, ..ShaderFeatures::NONE }, || {
        let rt = super::build_vehicle_rt_library(&lib).0.unwrap();
        let tag = |id: u32| rt.models.iter().find(|m| m.model_id == id).unwrap().vertices[0].color >> 24;
        let factor = lib.materials[4].params;
        let expected = |rough: f32, metal: f32| u32::from(crate::rt_scene::opaque_material_tag(factor[0] * rough, factor[1] * metal));
        assert_eq!(tag(1), expected(64. / 255., 1.));
        assert_eq!(tag(doors[1].unwrap()[0].unwrap()), expected(128. / 255., 0.));
    });
}

/// (`--interior-light`) The light rail car the rays trace, its panes left out: from the aisle
/// most ways end on the car and a good share leave by the windows; with the panes in, few do.
#[test]
fn rail_lrv4_rays_leave_by_its_windows() {
    let root = eo_kit::repo_root().expect("repo root");
    let mut lib = Library::default();
    let car = rail_lrv4::install(&mut lib, &root, None, true).unwrap();
    let m = lib.models[car as usize];
    let gm = [1usize, 2, 0].iter().find_map(|&k| lib.meshes.get(m.meshes[k] as usize)).expect("its traced level");
    let tris = |first: u32, count: u32| -> Vec<[Vec3; 3]> {
        lib.indices[first as usize..(first + count) as usize]
            .chunks_exact(3)
            .map(|t| [0, 1, 2].map(|k| Vec3::from(lib.vertices[(gm.base_vertex + t[k] as i32) as usize].pos)))
            .collect()
    };
    let walls = tris(gm.first_index, gm.index_count);
    let panes = tris(gm.glass_first, gm.glass_count);
    let meets = |tris: &[[Vec3; 3]], o: Vec3, d: Vec3| {
        tris.iter().any(|t| {
            let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
            let p = d.cross(e2);
            let det = e1.dot(p);
            if det.abs() < 1e-12 {
                return false;
            }
            let s = o - t[0];
            let (u, q) = (s.dot(p) / det, s.cross(e1));
            let v = d.dot(q) / det;
            u >= 0.0 && v >= 0.0 && u + v <= 1.0 && e2.dot(q) / det > 0.02
        })
    };
    let n = 300;
    for z in [-5.3, 4.5] {
        let (mut by_wall, mut by_pane) = (0, 0);
        for i in 0..n {
            let h = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let (r, a) = ((1.0 - h * h).sqrt(), i as f32 * 2.399_963);
            let (o, d) = (Vec3::new(0.0, 2.2, z), Vec3::new(r * a.cos(), h, r * a.sin()));
            if !meets(&walls, o, d) {
                by_pane += usize::from(meets(&panes, o, d));
                by_wall += 1;
            }
        }
        let out = by_wall as f64 / n as f64;
        eprintln!("light rail car at z {z}: {:.0} % of the ways leave, {by_pane} of them by a pane", out * 100.0);
        assert!((0.06..0.45).contains(&out) && by_pane * 10 > by_wall * 6, "{z}: {out}, {by_pane} of {by_wall}");
    }
}

/// (`--interior-light`) Measured in the station before it: the car's white side at 0.87 linear
/// beside a platform floor at 0.05. White paint beside concrete in one light is about 3 times it.
#[test]
fn rail_in_a_station_stands_at_the_stations_level() {
    let src = crate::wgsl!("../agents_draw.wgsl");
    let level = |name: &str| -> f64 {
        let (_, rest) = src.split_once(&format!("const {name}: f32 = ")).unwrap();
        rest.split_once(';').unwrap().0.parse().unwrap()
    };
    let (hall, cabin) = (level("AG_RAIL_HALL_LEVEL"), level("AG_RAIL_CABIN_LEVEL"));
    let ratio = 0.87 * hall / 0.05;
    assert!(ratio > 2.5 && ratio < 4.0, "{ratio}");
    assert!(cabin > hall && cabin < 2.0 * hall, "the saloon a little brighter, not glaring");
    assert!((20_000.0..=40_000.0).contains(&eo_sky::photometry::LOW_BEAM_PEAK_CD));
    assert_eq!(eo_agents::rail::CAR, 1, "sky_lights.wgsl reads pad.x 1 as rolling stock");
}

/// (`--true-sources`) With every source at zero nothing of the rail's, a rider's or a
/// station's own stands: the authored rail light, the dim riders' lift and the saloon's
/// painted glow are passed by, and a room has no floor of light.
#[test]
fn true_sources_leave_no_light_of_their_own() {
    let src = crate::wgsl!("../agents_draw.wgsl");
    for gate in [
        "if (rail_agent.anim > 0.0 && !TRUE_SOURCES) {",
        "if (subway_rider && !TRUE_SOURCES) {",
        "y > -2.5 || TRUE_SOURCES",
        "if (!TRUE_SOURCES) {\n                    g.s.albedo *= 0.54;",
    ] {
        assert!(src.contains(gate), "{gate}");
    }
    let bore = crate::wgsl!("../structures.wgsl");
    assert!(bore.contains("select(0.0, skyu.twi.w, on) * (1.0 - look.sources.x);"));
    let room = crate::interior_volumes::InteriorVolume::from_basis([0.0; 2], [1.0, 0.0], [0.0, 1.0], [10.0; 2], 0.0, 4.0, 0)
        .unwrap()
        .with_ambient_floor([1.0; 3], 0.2);
    let [r, g, b, base] = crate::room_base::sources_only(room).ambient_floor;
    assert_eq!([r * base, g * base, b * base], [0.0; 3]);
    assert!(base > 0.0);
}

/// A train below ground has its low beam on at any hour, in the station's units.
#[test]
fn a_train_below_ground_has_its_beam_on_by_day() {
    let src = crate::wgsl!("../sky_lights.wgsl");
    assert!(src.contains("let below = beams && a.anim > 0.0;"));
    assert!(src.contains("const LT_BELOW_BEAM: f32 = 20000.0 * 6.2e-5;"));
    assert!((crate::room_base::units_per_nit() / 6.2e-5 - 1.0).abs() < 0.02);
    assert_eq!(eo_sky::photometry::LOW_BEAM_PEAK_CD, 20_000.0);
}

/// Only the leading cab has headlamps: its beam, and its lens alone shines white.
#[test]
fn only_the_leading_car_has_headlamps() {
    assert_eq!(eo_agents::rail::LEAD, 8_388_608);
    assert!(crate::wgsl!("../sky_lights.wgsl").contains("(a.clip & LT_RAIL_LEAD) == 0u"));
    assert!(crate::wgsl!("../agents_draw.wgsl").contains("if ((a.clip & 8388608u) == 0u) { front = vec3f(0.); }"));
}

/// A boat's single shell seen from its cabin is its liner, not its outside paint.
#[test]
fn a_boats_hull_seen_from_its_cabin_is_its_liner() {
    let src = crate::wgsl!("../props_draw.wgsl");
    assert!(src.contains("inst.model < PR_BOAT_END && pr_indoors(frame.cam_pos.xyz)"));
}
