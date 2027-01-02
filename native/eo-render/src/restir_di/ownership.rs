//! Exercise the clustered lamp gate against the ray proposal predicate. Keep
//! visibility independent: a blocked ray must never restore the raster term.
use crate::look::{ShaderFeatures, with_shader_features};

fn function<'a>(src: &'a str, name: &str) -> &'a str {
    let begin = src.find(&format!("fn {name}(")).unwrap();
    &src[begin..begin + src[begin..].find("\n}").unwrap() + 2]
}

#[test]
fn direct_road_shadow_slots_preserve_only_pool_tags_and_storey_cuts() {
    use crate::wgsl_cpu::{Shader, V};
    let common = crate::look::sf_select(crate::wgsl!("../look_common.wgsl"));
    let src = [
        function(crate::wgsl!("../light_shadow.wgsl"), "ls_receiver_pad"),
        function(&common, "lk_di_support"),
    ].join("\n");
    let shader = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
    for kind in [0, 1, 3, 4, 11] {
        for slot in [-1., 1., 31.] {
            for (original, tag) in [
                (0., 0.), (0.125, 0.), (0.25, 0.25), (0.375, 0.375),
                (-0.75, 0.25), (-0.625, 0.375), (3.25, 0.25), (8.375, 0.375),
                (-999.75, 0.), (-999.625, 0.),
            ] {
                let road = matches!(kind, 0 | 3);
                let expected = if original < -500. && slot < 1. {
                    original
                } else if road {
                    slot + tag
                } else {
                    slot
                };
                let pad = shader.call("ls_receiver_pad", vec![V::U(kind), V::F(original), V::F(slot)])
                    .unwrap().f();
                assert_eq!(pad, expected, "kind {kind}, input {original}, slot {slot}");
                let allowed = shader.call("lk_di_support",
                    vec![V::U(kind), V::F(4.), V::F(1.), V::F(0.), V::F(pad)]).unwrap();
                assert_eq!(allowed, V::B(!(road && tag == 0.375)), "kind {kind}, pad {pad}");
            }
        }
    }
}

#[test]
fn direct_diffuse_has_one_owner_gpu() {
    for pt in [false, true] {
        let flags = ShaderFeatures {
            restir_di: true,
            pt_restir_di: pt,
            garage_lights: true,
            supermarket: true,
            ..ShaderFeatures::NONE
        };
        let (city, trace) = with_shader_features(flags, || {
            (crate::look::city_shader_source(), super::shader_source())
        });
        let common = function(&city, "lk_di_support");
        let proposal = function(&trace, "rdi_light_eligible");
        let init = function(&city, "rtg_init");
        let receiver = &city[city.find("var rdi_skip =").unwrap()..];
        let receiver = &receiver[..receiver.find("// CAR_DI_COVERAGE").unwrap()];
        let gate = &city[city.find("var diffuse = pigment;").unwrap()..];
        let gate = &gate[..gate.find("// CAR_DI_LAMP").unwrap()];
        let probe = format!(
            r#"
struct RtLocalLight {{ kind: u32, range: f32, intensity: f32, cos_outer: f32, pad: f32 }}
struct Frame {{ copy_step: vec3f }}
struct Look {{ ao_params: vec3f }}
struct Material {{ flags: u32 }}
const F_THIN_GLASS = 1u;
const GL_ENCLOSURE = true;
var<private> rtg_a: vec4f;
var<private> rtg_b: vec4f;
var<private> rtg_c: vec4f;
var<private> rtg_d: vec4f;
var<private> rtg_n: vec4f;
var<private> rtg_k: vec4f;
var<private> rtg_di_active: bool;
var<private> sky_rdi_opaque: bool;
var<private> sky_rdi_diffuse: bool;
{common}
{proposal}
{init}
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    if (i != 1u) {{ rtg_init(); }}
    let frame = Frame(vec3f(select(0., 1., i == 2u)));
    let look = Look(vec3f(select(0., 10., i == 3u)));
    let m = Material(F_THIN_GLASS);
    let glass = i == 4u;
    let lk_rt_is_glass = i == 5u;
    let gl_e = select(1., 0.5, i == 6u);
    let gs_wet_tun = i == 7u;
    {receiver}
    let pigment = vec3f(0.25, 0.5, 0.75);
    let original = select(select(select(0u, 5u, i == 8u), 6u, i == 9u), 10u, i == 10u);
    let kind = select(original, 3u, (i >= 17u && i < 22u) || i >= 25u);
    var pad = 0.;
    if (i >= 14u) {{
        pad = array(.375, -.625, 12.375, .375, -.625, 12.375, 1., -999.75,
                    .25, -.75, 12.25, .25, -.75, 12.25, -999.625)[i - 14u];
    }}
    let li = RtLocalLight(kind, select(4., 0.1, i == 11u), 1., 0.2, pad);
    let d2_raw = select(0.001, 16., i == 12u);
    {gate}
    let covered = (i == 0u || i >= 8u) && !rtg_di_active;
    let traced = covered && rdi_light_eligible(li) && d2_raw < li.range * li.range;
    let visibility = select(1., 0., i == 13u);
    let direct = select(vec3f(0.), pigment * visibility, traced);
    results[2u * i] = vec4f(diffuse, select(0., 1., traced));
    results[2u * i + 1u] = vec4f(diffuse + direct, select(0., 1., rtg_di_active));
}}
"#
        );
        let rows =
            crate::metal_energy_tests::read_grid(probe, 29, 1).expect("GPU readback required");
        assert_eq!(rows.len(), 29);
        for (i, row) in rows.iter().enumerate() {
            let ray = !pt && matches!(i, 0 | 13 | 20..=28);
            let rgb = [0.25, 0.5, 0.75];
            assert_eq!(
                &row[..3],
                if ray { &[0.; 3] } else { &rgb },
                "raster {i}, PT {pt}"
            );
            assert_eq!(row[3], u8::from(ray) as f32, "traced {i}, PT {pt}");
            assert_eq!(
                &row[4..7],
                if ray && i == 13 { &[0.; 3] } else { &rgb },
                "total {i}, PT {pt}"
            );
            assert_eq!(row[7], u8::from(pt && i != 1) as f32);
        }
    }
}

#[test]
fn direct_room_scene_binding_follows_shader_features() {
    use wgpu::naga;
    for interior_volumes in [false, true] {
        let flags = ShaderFeatures { restir_di: true, interior_volumes, ..ShaderFeatures::NONE };
        with_shader_features(flags, || {
            for src in [
                super::identity_source(false, false, false, false, ""),
                super::specialized_source(true, true, true),
                super::penumbra::source(super::penumbra::Mode { fresh: true, history: true, tube: false, top: false }),
            ] {
                let src = crate::true_sources::enforced(src, true);
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let room = module.global_variables.iter().find_map(|(h, v)| {
                    v.binding.as_ref().filter(|b| b.group == 0 && b.binding == 18).map(|_| h)
                });
                assert_eq!(room.is_some(), interior_volumes);
                if let Some(h) = room {
                    for name in ["restir_initial", "restir_spatial"] {
                        let i = module.entry_points.iter().position(|p| p.name == name).unwrap();
                        assert!(!info.get_entry_point(i)[h].is_empty(), "{name} must read the scene volume table");
                    }
                }
            }
        });
    }
}

// No shadow geometry in this probe. Exercise the actual proposal, split
// donor exchange and incident RGB before the independent occlusion ray.
#[test]
#[ignore = "requires a native GPU"]
fn direct_room_irradiance_and_split_reuse_gpu() {
    use crate::interior_volumes::{IV_PORTAL_RIGHT, IV_SEAL_SKY, InteriorVolume};
    let room = |x| InteriorVolume::from_basis(
        [x, 0.], [1., 0.], [0., 1.], [4., 4.], 0., 3., IV_SEAL_SKY | crate::room_base::IV_ROOM_BASE,
    ).unwrap();
    let mut entry = room(0.).with_portal(0., 0., IV_PORTAL_RIGHT, 0.);
    // Right wall, middle half along z and the bottom two metres in height.
    entry.haze_params[3] = ((1024 << 12) | 3071) as f32;
    entry.probe_box_max[3] = 2730.;
    let mut invalid = room(6.);
    invalid.origin_extent[2] = 0.;
    let volumes = [entry, room(8.), invalid];
    let flags = ShaderFeatures {
        restir_di: true, interior_volumes: true, rt_interior_emitters: true,
        source_lighting: true, supermarket: true, ..ShaderFeatures::NONE
    };
    let (common, trace) = crate::car_lamp_master::with_car_lamp_master(false, || {
        with_shader_features(flags, || (crate::look::look_common_source(), super::specialized_source(true, true, true)))
    });
    let section = |start: &str, end: &str| {
        let rest = &trace[trace.find(start).unwrap()..];
        &rest[..rest.find(end).unwrap()]
    };
    let types = section("struct DiReservoir {", "const RDI_INVALID_LIGHT:");
    let lamp = section("struct RtLocalLight {", "};");
    let bay = ["rt_local_lobe", "sky_bay_factor", "sky_bay_response"].map(|name| function(&trace, name)).join("\n");
    let rooms = section("const IV_MAX_VOLUMES:", "fn iv_eval(");
    let eval = section("fn rdi_light_eligible(", "fn rdi_initial_random(");
    let reuse = function(&trace, "rdi_split_reuse");
    let probe = format!(r#"
{common}
{types}
{lamp}}};
{bay}
var<private> look: Look;
var<private> rdi: RestirUniform;
var<private> lights: array<RtLocalLight, 2>;
const RT_NEON_LIGHT_KIND = 9u;
fn rt_headlight_shape(a: vec3f, b: vec3f, outer: f32, inner: f32, d: f32) -> f32 {{ return 0.; }}
fn rdi_light_count() -> u32 {{ return 2u; }}
fn rdi_light_at(i: u32) -> RtLocalLight {{ return lights[i]; }}
fn rdi_rank_history_matches(i: u32) -> bool {{ return true; }}
@group(0) @binding(18) var<storage, read> rt_interiors: array<InteriorVolume>;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
{rooms}
{eval}
{reuse}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    look.lx[20].w = select(3., 0., i == 5u);
    look.lx[21].w = select(1., 0., i == 6u);
    rdi.params.z = 20u;
    let up = vec3f(0., 1., 0.);
    let z = select(2., .25, i == 0u || i >= 5u);
    let p = vec3f(2., select(1., 2.25, i == 2u), z);
    let q = vec3f(select(select(6., -2., i == 3u), 10., i == 4u), p.y, z);
    let tube = RtLocalLight(p + .5*up, 200., vec3f(1.), 20., -up, -.3, .45,
        select(4u, 11u, i % 2u != 0u), .5, 0.);
    let street = RtLocalLight(q + .5*up, 200., vec3f(1.), 20., -up, 0., .45, 3u, 0., 0.);
    lights[0] = tube;
    lights[1] = street;
    lights[1].pos = tube.pos;
    // Both exchange candidates reach p. Only the tube needs an exit
    // opening to reach an outdoor donor at q. Force an exchange if legal.
    let here = DiReservoir(0u, 1., 1u, 2., 1., p.x, p.y, p.z);
    let donor = DiReservoir(1u, 1., 1u, 2., 1., q.x, q.y, q.z);
    let mixed = rdi_split_reuse(here, donor, up, up, true, vec2f(0.));
    results[2u*i] = vec4f(rdi_eval_irradiance(p, up, street).x, rdi_eval_p_hat(p, up, 1., street),
        rdi_eval_irradiance(q, up, tube).x, rdi_eval_p_hat(q, up, 1., tube));
    let face = vec3f(3.9999, 1., .25);
    var outside = street;
    outside.pos = vec3f(7., 2., .25);
    results[2u*i+1u] = vec4f(rdi_eval_irradiance(p, up, tube).x, f32(mixed.light_idx),
        rdi_eval_irradiance(face, vec3f(1., 0., 0.), outside).x,
        rdi_eval_irradiance(vec3f(6., 1., .25), up, outside).x);
}}
"#);
    for on in [true, false] {
        let src = crate::true_sources::enforced(probe.clone(), on);
        let rows = crate::metal_energy_tests::read_grid_with_input(
            src, 7, 1, Some((18, bytemuck::cast_slice(&volumes))),
        ).expect("GPU readback required");
        assert_eq!(rows.len(), 7);
        for (i, row) in rows.iter().enumerate() {
            // Wall, aperture, lintel, sealed side, second closed room, empty, disabled.
            let open = !on || matches!(i, 1 | 5 | 6);
            for &v in &row[..4] {
                assert!(if open { v > 0. } else { v == 0. }, "true sources {on}, case {i}: {row:?}");
            }
            assert_eq!(row[5], u8::from(open) as f32, "split donor {i}: {row:?}");
            assert!(row[4] > 0. && row[6] > 0. && row[7] > 0., "own room, outer face and street {i}: {row:?}");
        }
    }
}

// Probe the production target and final irradiance on either side of an
// authored shop floor. The other light families have no role in this probe.
#[test]
#[ignore = "requires a native GPU"]
fn direct_storey_cutoff_matches_clustered_and_rejects_stale_history_gpu() {
    let flags = ShaderFeatures { restir_di: true, ..ShaderFeatures::NONE };
    let trace = with_shader_features(flags, super::shader_source);
    let city = crate::wgsl!("../sky_light.wgsl");
    let functions = ["lk_di_support", "rt_local_lobe", "rdi_history_domain", "rdi_light_eligible",
        "rdi_eval_irradiance", "rdi_eval_p_hat"]
        .map(|name| function(&trace, name)).join("\n");
    let beams = crate::lamp_beams::splice_for("// car-beam-fns\n".into(), true);
    let functions = crate::lamp_beams::splice_for(functions, true);
    let (_, cut) = city.split_once("// (`--lamps-stay-on-their-storey`)\n        if (").unwrap();
    let (cut, _) = cut.split_once(") {").unwrap();
    let probe = format!(r#"
struct RtLocalLight {{
    pos: vec3f, intensity: f32, color: vec3f, range: f32, dir: vec3f, cos_outer: f32,
    cos_inner: f32, kind: u32, size: f32, pad: f32,
}}
const RT_NEON_LIGHT_KIND = 9u;
const NT_REAR_KIND = 7u;
const NT_REAR_V = 1.;
const NT_REAR_H = 1.;
fn nt_lobe(a: vec3f, b: vec3f, v: f32, h: f32) -> f32 {{ return 0.; }}
fn rt_headlight_shape(a: vec3f, b: vec3f, outer: f32, inner: f32, d: f32) -> f32 {{ return 0.; }}
fn lk_luma(rgb: vec3f) -> f32 {{ return rgb.x; }}
const TRUE_SOURCES = false;
{beams}
{functions}
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    if (i >= 6u) {{
        let high = (i & 1u) != 0u;
        let reach = select(70., 130., high);
        let ahead = select(15., 35., i >= 8u);
        let wall = vec3f(0., 0.35, ahead);
        var sides = vec2f(0.);
        for (var s = 0u; s < 2u; s++) {{
            let lamp = RtLocalLight(vec3f(select(0.62, -0.62, s == 1u), 0.65, 0.), CAR_BEAM_UNIT_CD,
                vec3f(1.), reach, normalize(vec3f(0., -0.0819, 1.)), cos(0.7), cos(0.5), 1u,
                select(0., 1., high), 0.);
            sides[s] = rdi_eval_irradiance(wall, vec3f(0., 0., -1.), lamp).x;
        }}
        results[2u*i] = vec4f(sides, sides.x + sides.y, 0.);
        results[2u*i+1u] = vec4f(0.);
        return;
    }}
    let y = array(-2.125, -2., -1.875, -2.125, -2.125, -2.125);
    let tag = array(-1002., -1002., -1002., -1003., 0., 3.);
    let world = vec3f(0., y[i], 0.);
    let up = vec3f(0., 1., 0.);
    let li = RtLocalLight(world + 2. * up, 4., vec3f(1.), 4., -up, -0.3, 0.45,
        select(4u, 11u, (i & 1u) != 0u), 0.5, tag[i]);
    let clustered = select(1., 0., {cut});
    let irr = rdi_eval_irradiance(world, up, li);
    let target_y = rdi_eval_p_hat(world, up, 1., li);
    let key = rdi_history_domain(li.pad);
    results[2u*i] = vec4f(irr, target_y);
    results[2u*i+1u] = vec4f(clustered, select(0., 1., key == rdi_history_domain(-1002.)),
        select(0., 1., key == rdi_history_domain(0.)), 0.);
}}
"#);
    let rows = crate::metal_energy_tests::read_grid(probe, 10, 1).expect("GPU readback required");
    assert_eq!(rows.len(), 10);
    let (rows, headlights) = rows.split_at(6);
    let records = crate::lamp_beams::Beams::read();
    for (i, row) in headlights.iter().enumerate() {
        let ahead = if i < 2 { 15. } else { 35. };
        let expected = records.lux(ahead, 0., 0.35, false, i % 2 != 0);
        assert!(row[0] > 0. && row[1] > 0.);
        assert!((row[2] - expected).abs() < expected * 0.005, "lamp {i}: {row:?} vs {expected}");
    }
    assert_eq!(rows.len(), 6);
    for (i, row) in rows.iter().enumerate() {
        // Four candela at two metres, range four, window (1 - 1/16)^2.
        let expected = if i == 0 { 0. } else { 225. / 256. };
        assert_eq!(&row[..4], &[expected; 4], "storey {i}");
        assert_eq!(row[4], f32::from(u8::from(i != 0)));
        assert_eq!(row[5], f32::from(u8::from(i < 3)), "same floor {i}");
        assert_eq!(row[6], f32::from(u8::from(i >= 4)), "atlas ownership {i}");
    }
}

#[test]
fn direct_sky_window_binding_matches_all_reservoir_layouts() {
    use super::{SKY_BINDING, identity_source, penumbra, sky_supported, sky_window};
    use wgpu::naga;
    let bytes = std::mem::size_of::<crate::sky::SkyUniform>() as u64;
    let mut limits = wgpu::Limits::default();
    assert!(sky_supported(&limits, bytes));
    assert!(!sky_supported(&limits, bytes - 1));
    limits.max_bindings_per_bind_group = SKY_BINDING;
    assert!(!sky_supported(&limits, bytes));
    limits.max_bindings_per_bind_group += 1;
    limits.max_uniform_buffers_per_shader_stage = 4;
    assert!(!sky_supported(&limits, bytes));
    limits.max_uniform_buffers_per_shader_stage = 5;
    limits.max_uniform_buffer_binding_size = (bytes - 1) as _;
    assert!(!sky_supported(&limits, bytes));

    for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        with_shader_features(features, || {
            let variants = [
                (false, identity_source(false, false, false, false, "")),
                (true, identity_source(true, false, false, true, "")),
                (true, identity_source(true, true, true, true, "")),
                (true, penumbra::source(penumbra::Mode { fresh: true, history: true, tube: true, top: true })),
            ];
            for (validated, src) in variants {
                for bound in [false, true] {
                    let code = sky_window(src.clone(), bound);
                    let module = naga::front::wgsl::parse_str(&code)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                    let mut slots = Vec::new();
                    for (h, var) in module.global_variables.iter() {
                        let Some(b) = var.binding.as_ref().filter(|b| b.group == 1) else { continue };
                        // Shared fragment-only optics may also be declared.
                        // No compute entry may read an unbound resource.
                        if b.binding > SKY_BINDING {
                            assert!((0..module.entry_points.len()).all(|i| info.get_entry_point(i)[h].is_empty()));
                            continue;
                        }
                        slots.push(b.binding);
                        if b.binding == SKY_BINDING {
                            assert_eq!(var.space, naga::AddressSpace::Uniform);
                            let naga::TypeInner::Struct { span, .. } = module.types[var.ty].inner else {
                                panic!("missing Sky struct");
                            };
                            assert!(u64::from(span) <= bytes);
                        }
                    }
                    slots.sort_unstable();
                    let mut expected = vec![0, 1, 2, 3, 4];
                    if validated { expected.push(5); }
                    if bound { expected.push(SKY_BINDING); }
                    assert_eq!(slots, expected);
                }
            }
        });
    }
}

// The direct target and final RGB must conserve the window's submitted
// luminance times its area, including an oblique walk and the back plane.
#[test]
#[ignore = "requires a native GPU"]
fn direct_window_irradiance_matches_the_source_disc_gpu() {
    direct_window_grid(false, false);
}

#[test]
#[ignore = "requires a native GPU"]
fn direct_window_irradiance_follows_rated_sky_extinction_gpu() {
    direct_window_grid(true, false);
}

#[test]
#[ignore = "requires a native GPU"]
fn direct_road_angles_follow_frame_cinematic_optics_and_dusk_gpu() {
    direct_window_grid(true, true);
}

fn direct_window_prelude(sky: bool, night: bool) -> String {
    let flags = ShaderFeatures {
        source_lighting: true,
        restir_di: true,
        ..ShaderFeatures::NONE
    };
    let flags = ShaderFeatures { cinematic: true, night_light: night, ..flags };
    let trace = with_shader_features(flags, || super::sky_window(super::shader_source(), sky));
    let sky_functions = if sky {
        let mut source = ["sky_lamp_transmission", "sky_lamp_window", "sky_dusk_lamp_share"]
            .map(|name| function(&trace, name)).join("\n");
        source += &trace[trace.find("const SKY_CINE_COBRA_GAIN:").unwrap()..];
        source
    } else {
        String::new()
    };
    let functions = [
        "lk_di_support", "rt_local_lobe", "sky_bay_factor", "sky_bay_response", "rdi_light_eligible",
        "rdi_eval_irradiance", "rdi_eval_p_hat",
    ].map(|name| function(&trace, name)).join("\n");
    let beams = crate::lamp_beams::splice("// car-beam-fns\n".into());
    format!(r#"
struct RtLocalLight {{
    pos: vec3f, intensity: f32, color: vec3f, range: f32, dir: vec3f, cos_outer: f32,
    cos_inner: f32, kind: u32, size: f32, pad: f32,
}}
const RT_NEON_LIGHT_KIND = 9u;
const NT_REAR_KIND = 7u;
const NT_REAR_V = 1.;
const NT_REAR_H = 1.;
const LK_PI = 3.141592653589793;
const TRUE_SOURCES = false;
struct Sky {{ cloud3: vec4f, flags: vec4u, lamps: vec4f, extra: vec4f, atmo: vec4f }}
var<private> skyu: Sky;
const SKY_CINEMATIC = 131072u;
const SF_CINEMATIC = true;
const SF_NIGHT_LIGHT = {night};
const SKY_FOG = 4u;
fn sky_on(bits: u32, flag: u32) -> bool {{ return (bits & flag) != 0u; }}
fn transport_fast() -> bool {{ return false; }}
{sky_functions}
var<private> rated: bool;
fn transport_enabled(bit: u32) -> bool {{ return bit == 2048u && rated; }}
fn nt_lobe(a: vec3f, b: vec3f, v: f32, h: f32) -> f32 {{ return 0.; }}
fn rt_headlight_shape(a: vec3f, b: vec3f, outer: f32, inner: f32, d: f32) -> f32 {{ return 0.; }}
fn lk_luma(rgb: vec3f) -> f32 {{ return rgb.x; }}
{beams}
{functions}
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
"#)
}

#[test]
#[ignore = "requires a native GPU"]
fn direct_point_omni_and_vehicle_cones_gpu() {
    use eo_sky::lights::{LampKind, LampLight};
    let point = crate::sky::GpuLight::from_lamp(&LampLight {
        kind: LampKind::Point, dir: [0., -1., 0.], ..Default::default()
    });
    let prelude = direct_window_prelude(false, false);
    let raster = crate::wgsl!("../sky_light.wgsl");
    let raster = raster.split_once("} else if (li.kind >= 2u) {").unwrap().1
        .split_once("if (li.kind == 3u)").unwrap().0;
    let probe = format!(r#"{prelude}
fn clustered(li: RtLocalLight, ca: f32) -> f32 {{
    var shape = 0.;
    {raster}
    return shape;
}}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    let c = array(1., 0., -1., .5, .75, .3, .15, 1.)[i];
    let l = vec3f(sqrt(1. - c*c), c, 0.);
    let d = select(2., 4., i == 7u);
    let p = RtLocalLight(d*l, 4., vec3f(1., .5, .25), 4., vec3f(0., -1., 0.),
        {outer:?}, {inner:?}, {kind}u, 0., 0.);
    var spot = p;
    spot.kind = 3u;
    spot.cos_outer = .5;
    spot.cos_inner = 1.;
    var signal = p;
    signal.cos_outer = 0.;
    signal.cos_inner = .6;
    var roof = p;
    roof.cos_outer = -2.;
    roof.cos_inner = -1.5;
    let w = vec3f(0.);
    results[2u*i] = vec4f(rdi_eval_irradiance(w, l, p).x, rdi_eval_p_hat(w, l, .5, p),
        clustered(p, c), rdi_eval_irradiance(w, l, spot).x);
    results[2u*i+1u] = vec4f(rdi_eval_p_hat(w, l, .5, spot), clustered(spot, c),
        rdi_eval_irradiance(w, l, signal).x, rdi_eval_irradiance(w, l, roof).x);
}}
"#, outer = point.cos_outer, inner = point.cos_inner, kind = point.kind);
    let rows = crate::metal_energy_tests::read_grid(probe, 8, 1).expect("GPU readback required");
    assert_eq!(rows.len(), 8);
    // Below, beside, above, spot cutoff and midpoint, signal and roof midpoints, range cutoff.
    let ramp = |x: f32| { let t = x.clamp(0., 1.); t*t*(3.-2.*t) };
    for (i, c) in [1., 0., -1., 0.5, 0.75, 0.3, 0.15, 1.].into_iter().enumerate() {
        let e = if i == 7 { 0. } else { 225. / 256. };
        let s = ramp(2.*c - 1.);
        let expected = [e, 0.5*e, 1., s*e, 0.5*s*e, s, e*ramp(c/0.6), e*ramp(c + 0.35)];
        for (j, want) in expected.into_iter().enumerate() {
            let got = rows[i][j];
            assert!((got - want).abs() < 0.00002, "lane {i} channel {j}: got {got}, expected {want}");
        }
    }
}

fn direct_window_grid(sky: bool, night: bool) {
    let prelude = direct_window_prelude(sky, night);
    let probe = format!(r#"{prelude}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    let slot = 8u * id.y + i;
    if (id.y >= 2u) {{
        // Same lifted spot and cobra head across the pool, its short axis
        // and the outer rolloff. The optics row also crosses dusk and night.
        let optics = id.y == 3u;
        skyu.flags.x = select(SKY_CINEMATIC, 0u, i == 6u);
        skyu.extra.y = select(0., 1., optics && i >= 4u);
        skyu.lamps.x = select(0., 1., optics && i < 4u);
        skyu.atmo.y = select(-.3, 0., i == 2u);
        // Exercise the angular distribution on nearby lamps with or
        // without a shadow slot. The last row is the bright handoff.
        let handoff = id.y == 4u;
        let near_pad = array(.25, -.75, 1.25, 2.25, 3.25, 8.25, 32.25, 63.25)[i];
        let pad = select(near_pad, near_pad + .125, handoff);
        let c = select(array(.16, .23, .35, .48268, .66, .82, .97, 1.)[i], 1., handoff);
        let ray = vec3f(sqrt(1.-c*c), c, 0.);
        let lean = select(vec3f(.05, -1., 0.), vec3f(0., -1., .05), i % 2u == 0u);
        let axis = select(normalize(lean), vec3f(0., -1., 0.), optics || i >= 6u);
        let up = vec3f(0., 1., 0.);
        let cobra = RtLocalLight(4.*ray, 16., vec3f(1., .5, .25), 8., axis, .258819, .5, 0u, 4., pad);
        let road = RtLocalLight(4.*ray, 16., vec3f(1., .5, .25), 8., -up, .258819, .5, 3u, 1., pad);
        results[2u*slot] = vec4f(rdi_eval_irradiance(vec3f(0.), up, cobra),
                                  rdi_eval_p_hat(vec3f(0.), up, .5, cobra));
        results[2u*slot+1u] = vec4f(rdi_eval_irradiance(vec3f(0.), up, road),
                                     rdi_eval_p_hat(vec3f(0.), up, .5, road));
        return;
    }}
    skyu.cloud3 = vec4f(.02, 1., 1., 0.);
    skyu.flags.x = select(0u, SKY_FOG, id.y != 0u);
    let depth = array(0.1, 2., 2., -1., 20., 1., 2., 200.);
    let d = vec3f(depth[i], select(0., 1.5, i == 2u), 0.);
    let normal = select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), i == 2u);
    let n = select(normal, -normal, i == 5u);
    rated = i >= 6u;
    let reach = select(20., 400., rated);
    let li = RtLocalLight(d, 66., vec3f(1., .5, .25), reach, vec3f(-1., 0., 0.), 0., 1., 4u, 6.6, 0.);
    let rgb = rdi_eval_irradiance(vec3f(0.), n, li);
    let y = rdi_eval_p_hat(vec3f(0.), n, .5, li);
    results[2u*slot] = vec4f(rgb, y);
    // Kind 3 points use the same d² floor and soft cone as the clustered
    // source. Control the normal separately from the lamp's cone angle.
    rated = false;
    let z = array(.1, .2, .25, .5, 1., 2., 3., 20.)[i];
    let cosine = array(1., 1., 1., .01, .5, 0., -1., 1.)[i];
    let axis = vec3f(-cosine, sqrt(1. - cosine * cosine), 0.);
    let spot = RtLocalLight(vec3f(z,0.,0.), 2., vec3f(1.,.5,.25), 20., axis, 0., 1., 3u, 0., 0.);
    let front = vec3f(1.,0.,0.);
    results[2u*slot+1u] = vec4f(rdi_eval_irradiance(vec3f(0.), front, spot),
        rdi_eval_p_hat(vec3f(0.), front, .5, spot));
}}
"#);
    let rows = crate::metal_energy_tests::read_grid(probe, 8, 5).expect("GPU readback required");
    assert_eq!(rows.len(), 40);
    for (slot, row) in rows[16..32].iter().enumerate() {
        check_road_probe(slot, row, sky, night);
    }
    for (slot, row) in rows[32..].iter().enumerate() {
        assert_eq!(*row, [0.; 8], "transition road lamp still sampled at {slot}, sky={sky}, night={night}");
    }
    for (slot, row) in rows[..16].iter().enumerate() {
        let i = slot % 8;
        let z: f64 = [0.1, 0.2, 0.25, 0.5, 1., 2., 3., 20.][i];
        let c: f64 = [1., 1., 1., 0.01, 0.5, 0., 0., 1.][i];
        let cone = c * c * (3. - 2. * c);
        let spot = 2. * cone * (1. - (z / 20.).powi(4)).powi(2) / (z * z).max(0.04);
        for (value, ratio) in row[4..].iter().zip([1., 0.5, 0.25, 0.5]) {
            let expected = spot * ratio;
            assert!((f64::from(*value) - expected).abs() <= expected * 0.0001,
                "native point {slot} got {value} expected {expected}");
        }
        let d: f64 = [0.1, 2., 2.5, 1., 20., 1., 2., 200.][i];
        let facing = match i {
            3..=5 => 0.,
            2 => 0.8 * 0.6,
            _ => 1.,
        };
        let r2 = 6.6 / std::f64::consts::PI;
        let reach = if i >= 6 { 400. } else { 20. };
        // The rated lamps in this grid lie fully inside the outer taper.
        let win = if sky && i >= 6 {
            if slot >= 8 { (-0.02 * d).exp() } else { 1. }
        } else {
            (1. - (d / reach).powi(4)).powi(2)
        };
        let min_d2 = if i >= 6 { 0. } else { 0.04 };
        let lux = 66. * facing * win / (r2 + (d*d).max(min_d2));
        for (channel, ratio) in [1., 0.5, 0.25, 0.5].into_iter().enumerate() {
            let expected = lux * ratio;
            let actual = f64::from(row[channel]);
            assert!((actual - expected).abs() <= expected * 0.0001,
                "bay {i} sky {sky} fog {} channel {channel}: {actual} vs {expected}", slot >= 8);
        }
    }
}

// Compare the clustered attenuation block with both the proposal target
// and final diffuse RGB. Neither floor focus switch requires a sky binding.
#[test]
#[ignore = "requires a native GPU"]
fn direct_road_floor_focus_matches_clustered_irradiance_gpu() {
    for (radiance_cache, hybrid_reflect) in [(false, false), (true, false), (false, true), (true, true)] {
        let flags = ShaderFeatures {
            restir_di: true, radiance_cache, hybrid_reflect, ..ShaderFeatures::NONE
        };
        let (city, trace) = with_shader_features(flags, || (
            crate::look::sf_select(crate::wgsl!("../sky_light.wgsl")), super::shader_source()
        ));
        let raster = &city[city.find("var e = li.intensity * shape * w2").unwrap()..];
        let raster = &raster[..raster.find("if (LS_SHADER").unwrap()];
        let functions = [
            "lk_di_support", "rt_local_lobe", "lk_road_floor_irradiance", "rdi_light_eligible",
            "rdi_eval_irradiance", "rdi_eval_p_hat",
        ].map(|name| function(&trace, name)).join("\n");
        let probe = format!(r#"
struct RtLocalLight {{
    pos: vec3f, intensity: f32, color: vec3f, range: f32, dir: vec3f, cos_outer: f32,
    cos_inner: f32, kind: u32, size: f32, pad: f32,
}}
const RT_NEON_LIGHT_KIND = 9u;
const NT_REAR_KIND = 7u;
const NT_REAR_V = 1.;
const NT_REAR_H = 1.;
fn nt_lobe(a: vec3f, b: vec3f, v: f32, h: f32) -> f32 {{ return 0.; }}
fn rt_headlight_shape(a: vec3f, b: vec3f, outer: f32, inner: f32, d: f32) -> f32 {{ return 0.; }}
fn lk_luma(rgb: vec3f) -> f32 {{ return rgb.x; }}
{functions}
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    let up = vec3f(0., 1., 0.);
    let n = select(up, vec3f(.7599342, .65, 0.), i == 2u);
    let l = select(up, vec3f(.8, .6, 0.), i == 1u);
    let axis = select(-up, vec3f(.8660254, -.5, 0.), i == 3u);
    let li = RtLocalLight(4.*l, 16., vec3f(1., .5, .25), 8., axis, 0., 1., select(3u, 0u, i == 4u), 1., 0.);
    let ca = dot(-l, axis);
    let shape = smoothstep(0., 1., ca);
    let w2 = .9375 * .9375;
    let d2_eff = 16.;
    let nl = dot(n, l);
    {raster}
    let p = vec3f(0.);
    results[2u*i] = vec4f(rdi_eval_irradiance(p, n, li), rdi_eval_p_hat(p, n, .5, li));
    results[2u*i+1u] = vec4f(e);
}}
"#);
        let rows = crate::metal_energy_tests::read_grid(probe, 5, 1).expect("GPU readback required");
        assert_eq!(rows.len(), 5);
        for (i, row) in rows.iter().enumerate() {
            let base = [1., 0.648 * 0.6, 0.65, 0.5, 1.][i] * 0.9375_f32.powi(2);
            let gain = if (radiance_cache || hybrid_reflect) && i < 2 {
                0.74 + 0.54 * [1_f32, 0.6][i].powf(1.9)
            } else {
                1.
            };
            for (value, ratio) in row.iter().zip([1., 0.5, 0.25, 0.5, 1.]) {
                let expected = base * gain * ratio;
                assert!((*value - expected).abs() < 0.0001 * expected,
                    "cache {radiance_cache}, hybrid {hybrid_reflect}, lamp {i}: {row:?} vs {expected}");
            }
        }
    }
}

fn check_road_probe(slot: usize, row: &[f32; 8], sky: bool, night: bool) {
    use eo_sky::cine_lamps::{cobra_shape, nl_cobra_shape, pool_window};
    let i = slot % 8;
    let c: f64 = [0.16, 0.23, 0.35, 0.48268, 0.66, 0.82, 0.97, 1.][i];
    let smooth = |lo: f64, hi: f64, x: f64| {
        let t = ((x - lo) / (hi - lo)).clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    let outer = 0.258819;
    let upright = slot >= 8 || i >= 6;
    let along = if upright { 0.5 } else { (i % 2) as f64 };
    let ca = if upright { c } else {
        (c - 0.05 * along * (1. - c*c).sqrt()) / 1.0025_f64.sqrt()
    };
    let mut cobra = if !sky || i == 6 {
        (1. + 1.5 * (1. - ca*ca)) * smooth(outer, 0.5, ca)
    } else if night {
        nl_cobra_shape(c, along)
    } else {
        cobra_shape(c, along)
    };
    let mut spot = smooth(outer, if sky && night { outer + 0.6 * (1.-outer) } else { 0.5 }, c);
    if sky && slot >= 8 {
        if i < 4 {
            let optics = (1. + 1.5 * (1. - c*c).min(0.75)) * smooth(0.1736, 0.5, c);
            cobra = optics * if i == 2 { 0.25 } else { 1. };
            spot = cobra;
        } else {
            cobra *= c.powf(1.5);
            spot *= c.powf(1.5);
        }
    }
    for (kind, shape) in [cobra, spot].into_iter().enumerate() {
        let y = shape * c * pool_window(4., 8.);
        for (k, ratio) in [1., 0.5, 0.25, 0.5].into_iter().enumerate() {
            let expected = y * ratio;
            let got = f64::from(row[4*kind + k]);
            assert!((got-expected).abs() <= expected * 0.0001,
                "road {slot} kind {kind} sky {sky} night {night} channel {k}: {got} vs {expected}");
        }
    }
}

// Supply the G-buffer and light textures deterministically. Keep the live
// reconstruction, nearest fallback and composite arithmetic in the kernel.
#[test]
fn direct_receiver_classes_and_missing_taps_gpu() {
    let source = crate::wgsl!("../rt_composite.wgsl");
    let sample = &source[source.find("struct RcSample {").unwrap()..];
    let sample = &sample[..sample.find("};").unwrap() + 2];
    let functions = [
        "rc_value",
        "rc_multi_bounce",
        "rc_di_taps",
        "rc_di_has_light",
        "rc_upsample_restir",
    ]
    .map(|name| function(&source, name))
    .join("\n");
    let add = &source[source.find("var sample_di =").unwrap()..];
    let add = &add[..add.find("// sf:end").unwrap()];
    let kernel = format!(
        r#"
{sample}
const RC_GLASS_ALPHA = 0.85;
struct View {{ size: vec4f, restir: vec2f }}
struct Look {{ inv_view_proj: mat4x4f, cam_fwd: vec3f }}
var<private> rc_view: View;
var<private> look: Look;
var<private> test: u32;
var<private> loads: u32;
fn rc_debug() -> bool {{ return false; }}
fn read_direct(p: vec2i, level: i32) -> vec4f {{
    loads += 1u;
    if ((test == 9u && p.x == 0) || test == 12u) {{ return vec4f(65., 8., 1., 1.); }}
    return select(vec4f(1., 2., 3., 1.), vec4f(0.), test == 5u);
}}
fn read_normal(p: vec2i, level: i32) -> vec4f {{
    let glass = (test == 9u && p.x == 0) || test == 12u;
    let none = test == 3u;
    return vec4f(.5, .5, 1., select(select(.67, 1., glass), 0., none));
}}
fn read_depth(p: vec2i, level: i32) -> f32 {{
    if (test == 4u) {{ return 0.; }}
    if (test == 10u || test == 12u) {{ return .64; }} // only the nearest-depth fallback qualifies
    return .5;
}}
fn read_response(p: vec2i, level: i32) -> vec4f {{
    // The material hook attenuates the diffuse response for fog and groom coverage.
    let keep = select(select(1., .25, test == 6u), .75, test == 7u);
    return vec4f(vec3f(keep), 1.);
}}
{functions}
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    test = id.x;
    rc_view = View(vec4f(2.,2.,4.,4.), vec2f(select(1.,0.,test == 11u), 1.));
    look = Look(mat4x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.),
        vec4f(0.,0.,1.,0.), vec4f(0.,0.,0.,1.)), vec3f(0.,0.,1.));
    let moving = test == 1u || test == 7u;
    let gn = vec4f(.5, .5, 1., select(select(.67, .333, moving), 1., test == 2u));
    let debug_view = false;
    let p = vec2i(1);
    let vd = .5;
    let n_up = vec3f(0.,0.,1.);
    var add = select(vec3f(0.), vec3f(.5), test == 8u);
    var any_term = false;
    {add}
    results[2u * test] = vec4f(add, select(0., 1., any_term));
    results[2u * test + 1u] = vec4f(f32(loads));
}}
"#
    )
    .replace("textureLoad(rc_restir_di, ", "read_direct(")
    .replace("textureLoad(rc_gb_n, ", "read_normal(")
    .replace("textureLoad(rc_depth, ", "read_depth(")
    .replace("textureLoad(rc_gb_b, ", "read_response(");
    let rows = crate::metal_energy_tests::read_grid(kernel, 13, 1).expect("GPU readback required");
    for (i, row) in rows.iter().enumerate() {
        let keep = match i {
            2..=5 | 11 | 12 => 0.,
            6 => 0.25,
            7 => 0.75,
            _ => 1.,
        };
        let specular = if i == 8 { 0.5 } else { 0. };
        for (k, &v) in row[..3].iter().enumerate() {
            let expected = specular + (k + 1) as f32 * keep;
            assert!(
                (v - expected).abs() < 1e-5,
                "case {i}, channel {k}: {v} vs {expected}"
            );
        }
        assert_eq!(row[3], u8::from(keep > 0.) as f32, "coverage {i}");
        assert_eq!(
            row[4],
            if matches!(i, 2 | 11) { 0. } else { 4. },
            "loads {i}"
        );
    }
}
