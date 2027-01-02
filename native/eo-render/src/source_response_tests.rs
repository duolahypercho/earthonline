// The input rig supplies an already shadowed directional key and a single
// point lamp. Everything from diffuse response to plate tagging and the
// legacy fills below is specialized production WGSL.
#[test]
fn source_response_gpu_passive_surfaces_respond_to_incident_light_only() {
    assert_eq!(crate::sky::BOUNCE_LIGHT_KIND, 5);
    for source_lighting in [false, true] {
        let f = ShaderFeatures {
            source_lighting,
            aaa_buildings: crate::look::AAA_DETAIL,
            photoreal: true,
            ..ShaderFeatures::NONE
        };
        let (props, draw, lite, sky) = with_shader_features(f, || {
            (
                sf_select(crate::wgsl!("props_draw.wgsl")),
                sf_select(crate::wgsl!("draw.wgsl")),
                sf_select(crate::wgsl!("look_light.wgsl")),
                sf_select(crate::wgsl!("sky_light.wgsl")),
            )
        });
        let plain = with_shader_features(ShaderFeatures { photoreal: false, ..f }, || {
            sf_select(crate::wgsl!("sky_light.wgsl"))
        });
        let prop_types = crate::wgsl!("props_types.wgsl");
        let mut src = String::new();
        for flag in ["PR_PLATE", "PR_LENS", "PR_PED_HAND", "PR_PED_WALK", "PR_LEAF", "PR_LAMP_GLOW"] {
            let prefix = format!("const {flag}:");
            src += props.lines().find(|line| line.starts_with(&prefix)).unwrap();
            src += "\n";
        }
        // the sign's fill reads the aged-signs switch (`--aged-signs`), a feature constant.
        src += f.wgsl().lines().find(|line| line.starts_with("const SF_AGED_SIGNS:")).unwrap();
        src += "\nconst TRUE_SOURCES = false;\n";
        src += "\n";
        src += prop_types.lines().find(|line| line.starts_with("const PR_SIGN_PLATE:")).unwrap();
        src += "\nfn pr_rot(";
        src += prop_types.split_once("fn pr_rot(").unwrap().1.split_once("\n}").unwrap().0;
        src += "\n}\n";
        if source_lighting {
            src += "var<private> sky_retroreflector:";
            src += sky.split_once("var<private> sky_retroreflector:").unwrap().1.split_once("\n}").unwrap().0;
            src += "\n}\n";
        }
        src += r#"
const LK_PI = 3.14159265359;
const COURTYARD_BOUNCE_BIT = 65536u;
const PR_F_RETRO_VIEWER = 128u;
struct Input { world: vec3f, local: vec3f, object: u32 }
struct Mat { flags: u32, emissive: vec4f }
struct Instance { model: u32, yaw: f32 }
struct Surface { albedo: vec3f, n: vec3f, ao: f32 }
struct Rig { key: vec4f, key_dir: vec4f, hemi_sky: vec4f, cam_pos: vec4f, night: vec4f, mode: vec4u, kind: u32 }
var<private> look: Rig;
var<private> frame: Rig;
var<private> skyu: Rig;
var<private> pr: Rig;
var<private> objects: array<Rig,1>;
fn house_bit(word: u32, bit: u32) -> bool { return (word & bit) != 0u; }
fn lk_practical_gain() -> f32 { return 1.; }
fn st_noise(uv: vec2f) -> f32 { return 0.5; }
var<private> key: vec3f;
var<private> l: vec3f;
var<private> lamp: vec3f;
var<private> e: f32;
var<private> li: Rig;

fn look_light(s: Surface, m: Mat, v: vec3f, world: vec3f, n_light: vec3f, object: u32) -> vec4f {
    let diffuse = s.albedo;
    let li_col = lamp;
    var out = vec3f(0.);
    let spec = vec3f(0.);
    let le_spec = 1.;
"#;
        for line in lite.lines().filter(|l| {
            l.contains("let source_diffuse = sky_source_diffuse(") || l.contains("var direct_d = key *")
        }) {
            src += line;
            src += "\n";
        }
        // The two city variants must evaluate the same retroreflector at
        // equal incident radiance and zero specular response.
        src += plain.lines().find(|s| s.contains("out = out + li_col * e * (")).unwrap();
        src += r#"
    let simple = out;
    out = vec3f(0.);
    let ph_col = li_col;
    let ph_e = e;
    let ph_spec = spec;
"#;
        src += sky.lines().find(|s| s.contains("out = out + ph_col * ph_e * (")).unwrap();
        src += r#"
    return vec4f(direct_d + out + m.emissive.rgb, length(out - simple));
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let in = Input(vec3f(0.), vec3f(0.,0.,0.01), 0u);
    let v = select(vec3f(0.,0.,1.), vec3f(0.,0.,-1.), i == 9u);
    let n_light = v;
    let n = vec3f(0.,1.,0.);
    let s = Surface(vec3f(0.8, 0.6, 0.4), v, 1.);
    var m = Mat(PR_PLATE, vec4f(0.));
    var inst = Instance(0u, 0.);
    if (i == 7u) { m.flags = 0u; }
    if (i == 8u) { m.flags |= PR_LENS; m.emissive = vec4f(2.,1.,0.5,0.); }
    if (i == 10u) { m.flags |= PR_LEAF; }
    if (i == 11u) { m.flags = 0u; inst.model = PR_SIGN_PLATE; }
    if (i == 12u) { li.kind = 5u; }
    let fa = 1.;
    // props_draw.wgsl's plate wear (`wear_retro`): none on an unweathered sign.
    var wear_retro = 0.;
    skyu.night = vec4f(1.);
    frame.cam_pos = vec4f(0.,0.,2.,1.);
    look.key = vec4f(1.);
    look.key_dir = vec4f(0.,1.,0.,0.);
    objects[0].kind = COURTYARD_BOUNCE_BIT;
    if (i == 0u) {
"#;
        let sign_fill = "let retro_viewer = fa < 1.0";
        let court_fill = "let upward = max(0.,n.y);";
        let rail_fill = "let night_r = smoothstep(0.35, 0.75, skyu.night.z);";
        assert_eq!(props.contains(sign_fill), !source_lighting);
        assert_eq!(draw.contains(court_fill), !source_lighting);
        assert_eq!(draw.contains(rail_fill), !source_lighting);
        assert_eq!(props.contains("sky_retroreflector"), source_lighting);
        assert_eq!(sky.contains("sky_source_diffuse"), source_lighting);
        assert_eq!(lite.contains("sky_source_diffuse"), source_lighting);
        let append_fill = |src: &mut String, text: &str, start: &str, end: &str| {
            if let Some((_, rest)) = text.split_once(start) {
                *src += start;
                *src += rest.split_once(end).unwrap().0;
                *src += "\n";
            }
        };
        append_fill(&mut src, &props, sign_fill, "} else if (!sign_front)");
        src += r#"
    }
    l = select(v, vec3f(0.6,0.,0.8), i == 4u);
    let lit = i == 1u || i == 6u;
    let visibility = select(1., 0., i == 5u || i == 6u);
    let dist = select(1., 2., i == 3u);
    if (lit) {
        key = vec3f(1.,0.9,0.8) * visibility;
    } else if (i != 0u) {
        lamp = vec3f(0.3,0.5,0.9);
        e = visibility * dot(v,l) / (dist*dist);
    }
"#;
        let call = "var c = look_light(s, m, v, in.world, n_light, 0u);";
        let (before, after) = props.split_once(call).unwrap();
        if source_lighting {
            src += &before[before.rfind("sky_retroreflector = false;").unwrap()..];
        }
        src += call;
        src += "\n";
        if source_lighting {
            let reset = after.trim_start().lines().next().unwrap();
            assert_eq!(reset, "sky_retroreflector = false;");
            src += reset;
        }
        src += r#"
    let second = look_light(s, Mat(0u, vec4f(0.)), v, in.world, n_light, 0u);
    var rm_emit = vec3f(0.);
"#;
        append_fill(&mut src, &draw, court_fill, "\n    }");
        src += "    let courtyard = rm_emit.r;\n    rm_emit = vec3f(0.);\n";
        append_fill(&mut src, &draw, rail_fill, "\n            }");
        src += r#"
    results[2u*i] = c;
    results[2u*i+1u] = vec4f(second.r, courtyard, rm_emit.r, m.emissive.r);
}
"#;
        let Some(rows) = read_grid(src, 13, 1) else { return };
        for (i, row) in rows.iter().enumerate() {
            let close = |a: f32, b: f32| {
                assert!((a - b).abs() < 3e-5, "case {i}, sources {source_lighting}: {a} != {b}");
            };
            if source_lighting {
                close(row[5], 0.);
                close(row[6], 0.);
            } else {
                close(row[5], 0.8 * 0.072);
                close(row[6], 0.96 * 0.068 * 0.86);
            }
            close(row[3], 0.);
            let gain = if !source_lighting || (7..=10).contains(&i) || i == 12 {
                1.
            } else if i == 4 {
                31. / 32.
            } else {
                9.
            };
            for ch in 0..3 {
                let irradiance = match i {
                    0 | 5 | 6 => 0.,
                    1 => [1., 0.9, 0.8][ch],
                    _ => [0.3, 0.5, 0.9][ch] * match i { 3 => 0.25, 4 => 0.8, _ => 1. },
                };
                let albedo = [0.8, 0.6, 0.4][ch];
                let emission = match i {
                    0 if !source_lighting => albedo * 0.24,
                    8 => [2., 1., 0.5][ch],
                    _ => 0.,
                };
                let ordinary = albedo * irradiance / std::f32::consts::PI;
                close(row[ch], ordinary * gain + emission);
                if ch == 0 {
                    close(row[4], ordinary);
                    close(row[7], emission);
                }
            }
        }
    }
}

#[test]
fn source_response_gpu_sheeting_white_furnace_cannot_create_diffuse_energy() {
    let f = ShaderFeatures { source_lighting: true, ..ShaderFeatures::NONE };
    let sky = with_shader_features(f, || sf_select(crate::wgsl!("sky_light.wgsl")));
    let mut src = String::from("var<private> sky_retroreflector:");
    src += sky.split_once("var<private> sky_retroreflector:").unwrap().1.split_once("\n}").unwrap().0;
    src += r#"
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * 2048u + id.x;
    let cv = 1. - f32(id.y) * 0.25;
    let v = vec3f(sqrt(1.-cv*cv), 0., cv);
    let ci = sqrt((f32(id.x)+0.5) / 2048.);
    let si = sqrt(1.-ci*ci);
    var energy = 0.;
    var asymmetry = 0.;
    sky_retroreflector = true;
    for (var j = 0u; j < 128u; j++) {
        let phi = (f32(j)+0.5) * (6.28318530718 / 128.);
        let l = vec3f(cos(phi)*si, sin(phi)*si, ci);
        let a = sky_source_diffuse(vec3f(1.), l, v, true).r;
        let b = sky_source_diffuse(vec3f(1.), v, l, true).r;
        energy += a / 128.;
        asymmetry = max(asymmetry, abs(a-b));
    }
    results[2u*i] = vec4f(energy, asymmetry, 0., 0.);
    results[2u*i+1u] = vec4f(0.);
}
"#;
    let Some(rows) = read_grid(src, 2048, 5) else { return };
    for (view, ring) in rows.chunks_exact(2048).enumerate() {
        let flux = ring.iter().map(|r| f64::from(r[0])).sum::<f64>() / ring.len() as f64;
        eprintln!("sheeting view {view} integrated diffuse {flux:.7}");
        assert!((31. / 32. - 0.0001..=1.0001).contains(&flux));
        if view == 0 {
            assert!((1. - flux).abs() < 0.0001);
        }
        assert!(ring.iter().all(|r| r[1] < 1e-5));
    }
}

// Sample the after-material vehicle reflection term with no incident
// light. Flashing lamp lenses, the sky and the clustered reflection path
// remain in the selected program on both sides.
#[test]
fn source_response_gpu_unlit_vehicle_has_no_night_stripe_emission() {
    for source_lighting in [false, true] {
        let f = ShaderFeatures {
            source_lighting,
            aaa_buildings: crate::look::AAA_BRDF,
            car_materials: true,
            car_reflections: true,
            ..ShaderFeatures::NONE
        };
        let agent = with_shader_features(f, || sf_select(crate::wgsl!("agents_draw.wgsl")));
        assert!(agent.contains("var live_env = ag_aaa_glass_env("));
        assert!(agent.contains("c = ag_car_finish("));
        assert!(agent.contains("var c = look_light("));
        let mut src = String::from(r#"
const TRUE_SOURCES = false;
struct Rig { night: vec4f, key: vec4f, world: vec3f }
var<private> look: Rig;
var<private> skyu: Rig;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn ag_aaa_night_refl("#);
        src += agent.split_once("fn ag_aaa_night_refl(").unwrap().1.split_once("\n}").unwrap().0;
        src += r#"
}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    var in: Rig;
    let night_w = f32(id.x);
    skyu.night = vec4f(night_w);
    let refl_v = vec3f(0.,0.,1.);
    let i = 2u*id.x;
"#;
        src += agent.lines().find(|line| line.contains("var nr_v =")).unwrap();
        src += r#"
    results[i] = vec4f(nr_v,1.);
    results[i+1u] = vec4f(0.);
}
"#;
        let Some(rows) = read_grid(src, 2, 1) else { return };
        for c in 0..3 {
            assert_eq!(rows[0][c], 0.);
            if source_lighting {
                assert_eq!(rows[1][c], 0.);
            } else {
                assert!(rows[1][c] > 0.01);
            }
        }
    }
}

// No hardware ray query is needed to test radiance after a known miss, a
// heightfield intersection or a glass hit. Use the two real specializations,
// including the analytic sky. Supply only geometry and inactive LUT bindings.
fn night_fixture_source(source_lighting: bool) -> String {
    fn block<'a>(src: &'a str, start: &str) -> &'a str {
        let s = &src[src.find(start).unwrap_or_else(|| panic!("missing {start}"))..];
        &s[..s.find("\n}").unwrap() + 2]
    }
    {
        let f = ShaderFeatures {
            source_lighting, unified_reflect: true, rt_reflect: true, glass_rt: true, traced_windows: true,
            aaa_buildings: crate::look::AAA_BRDF | crate::look::AAA_SKYLINE_FIELD,
            ..ShaderFeatures::NONE
        };
        let (city, rays) = with_shader_features(f, || {
            (crate::look::city_shader_source(), crate::rt_reflect::shader_source())
        });
        let mut src = String::new();
        src += block(&city, "struct Look {");
        src += "\n";
        for line in city.lines().filter(|l| l.starts_with("const GF_")) {
            src += line;
            src += "\n";
        }
        for (text, names) in [
            (&city, &["LK_DEG", "LK_PI", "SF_SOURCE_LIGHTING", "SF_UNIFIED_REFLECT", "SF_PHYS_SKY",
                "SF_AAA_CLOUD_REFL", "SF_GLASS_RT", "SF_AAA_SKYLINE_FIELD", "SF_CINEMATIC_SHADERS", "SF_TRUE_DARK",
                "SKY_CLOUDS", "SKY_CINEMATIC", "TRUE_SOURCES"][..]),
            (&rays, &["RT_F_GLASS", "RT_HF_FACADE", "WG_HIT_NEAR", "WG_HIT_FAR", "WG_STOREY_M",
                "WG_ROOM_M", "WG_NIGHT_ROOM", "WG_NIGHT_SHOP"][..]),
        ] {
            for name in names {
                let prefix = format!("const {name}:");
                src += text.lines().find(|l| l.starts_with(&prefix)).unwrap_or_else(|| panic!("missing {name}"));
                src += "\n";
            }
        }
        for (text, names) in [
            (&city, &["lk_luma", "lk_smooth", "lk_fex", "lk_sky_upper", "lk_band", "lk_ground_field",
                "lk_sky_sample", "lk_phys", "sky_vol_clouds_on", "sky_on", "aaa_hemi_oct_encode",
                "lk_regional_view", "lk_sh", "aaa_sky_with_clouds", "aaa_building_env", "lk_unified_env",
                "glass_schlick", "glass_igu"][..]),
            (&rays, &["rt_sh", "rt_rig_irradiance", "rr_hemi_oct", "rr_miss_sky", "rr_eval_miss",
                "wg_hash3", "wg_lamp", "wg_window_hit"][..]),
        ] {
            for name in names {
                let body = block(text, &format!("fn {name}("));
                src += &body.replace("textureSampleLevel(", "unused_lut(");
                src += "\n";
            }
        }
        src += r#"
struct Sky { night: vec4f, beam: vec4f, bloom_w2: vec4f, flags: vec4u, cirrus: vec4f, atmo: vec4f, atmo4: vec4f, cloud0: vec4f }
struct Refl { atmo_gain: vec4f, sky_flags: vec4f, fwd: vec4f, params: vec4f }
struct RtHit { flags: u32, t: f32, n: vec3f, hit: bool }
var<private> look: Look;
var<private> skyu: Sky;
var<private> rr: Refl;
var<private> skyline: vec3f;
var<private> sea: vec4f;
var<private> lut_reads: f32;
var<private> lk_grey_city: f32; // look_light.wgsl's: aaa_building_env reads it
const SKY_CINE_FULL = false;
const rr_atmo_view = 0u;
const rr_cloud_refl = 0u;
const rr_sky_samp = 0u;
const lk_atmo_view = 0u;
const lk_cloud_refl = 0u;
const lk_ao_samp = 0u;
fn unused_lut(t: u32, s: u32, uv: vec2f, mip: f32) -> vec4f {
    lut_reads += 1.;
    return vec4f(0.);
}
fn at_spectral(rgb: vec3f, scale: f32) -> vec3f { return rgb; }
fn at_view_uv(d: vec3f, sun: vec3f) -> vec2f { return d.xz; }
fn sf_field_on() -> bool { return true; }
fn sf_reflect_occlusion(p: vec3f, n: vec3f, d: vec3f) -> vec2f { return skyline.xy; }
fn rr_skyline_far_hit(p: vec3f, d: vec3f, start: f32) -> vec3f { return skyline; }
fn rt_eval_far_water(o: vec3f, d: vec3f, a: f32, b: f32, env: f32) -> vec4f { return sea; }
fn rt_hit(o: vec3f, d: vec3f, a: f32, b: f32) -> RtHit { return RtHit(0u, 0., vec3f(0.), false); }
fn rt_hit_light_ex(h: RtHit, o: vec3f, d: vec3f, e: f32, r: f32, b: bool) -> vec3f { return vec3f(0.); }

@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
    let i = id.x;
    let day = i == 4u || i == 5u || i == 8u || i == 9u || i == 13u || i == 14u || i == 16u;
    let gain = array<f32,3>(0.25, 1., 4.)[id.y];
    let night = select(1., 0., day);
    look.key.w = gain;
    look.cam_pos = vec4f(0., 1.7, 0., 1.);
    look.sun = vec4f(0., select(-0.6, 0.6, day), -0.8, 0.);
    look.key_dir = look.sun;
    look.rooms_env = vec4f(night, 1., 1., 0.);
    // Fully isotropic mean isolates a prescribed RGB sky. The analytic
    // airglow term is added separately, and only in lane 11.
    look.wx.y = 1.;
    look.beta_sum = vec4f(1.);
    look.tw.x = night;
    if (i == 3u || i == 4u || i == 10u) {
        look.mean = vec4f(0.04, 0.02, 0.01, 0.) * select(1., 2., i == 10u);
    }
    if (i == 11u) { look.tw2.y = 1.; }
    skyu.night.z = night;
    skyu.bloom_w2.z = 0.2 / gain;
    skyu.beam.x = 1.;
    skyu.atmo = look.sun;
    rr.sky_flags.z = 1.;
    rr.fwd.w = 400.;
    if (i == 5u) { look.key = vec4f(2., 1., 0.5, gain); }
    let pane = i == 6u || i == 7u || i == 9u;
    var dir = vec3f(0., 0.8, 0.6);
    if (i == 1u) { dir = normalize(vec3f(0., -0.015, 1.)); }
    if (i == 2u || i == 5u) {
        skyline = vec3f(1., 0.6, 800.);
        dir = normalize(vec3f(0., 0.1, 1.));
    }
    if (pane) { dir = normalize(vec3f(0., -0.15, 1.)); }
    // A downward ray with known ground radiance and no probe. Regional
    // misses must ignore even a bright SF tower or a nearer Bay hit.
    if (i >= 12u) {
        dir = vec3f(0., -0.6, 0.8);
        look.sh[0] = vec4f(1., 2., 3., 0.);
        if (i <= 14u) {
            look.lx[0].x = bitcast<f32>(0x3f800100u);
            skyline = vec3f(1., 1., 800.);
            if (day) { look.key = vec4f(8., 4., 2., gain); }
            if (i == 14u) { sea = vec4f(2., 3., 4., 500.); }
        }
    }
    let env = select(1., 0.5, i == 14u);
    let p = vec3f(0., 1., 0.);
    let n = vec3f(0., 0., -1.);
    let emitter = select(vec3f(0.), vec3f(0.25, 0.5, 1.), i == 6u);
    let raster = lk_unified_env(dir, 0.08, p, n, emitter, select(0., 1., pane), true, 1.) * env;
    var ray = rr_eval_miss(p, n, p, dir, 0.08, env).rgb;
    if (pane) {
        let h = RtHit(RT_F_GLASS | RT_HF_FACADE, 2., n, true);
        ray = wg_window_hit(h, p, -n, emitter, 1.);
    }
    let j = 2u * (grid.x * id.y + i);
    results[j] = vec4f(raster, lut_reads);
    results[j + 1u] = vec4f(ray, gain);
}
"#;
        src
    }
}

// Keep geometry queries deterministic and run the actual path tracer's
// incident cosine and deck attenuation. Columns vary shadow strength.
// Rows isolate a clear ray, a blocker, a cloud deck and a closed ceiling.
fn path_key_source(source_lighting: bool, enclosed_light: bool) -> String {
    let f = ShaderFeatures {
        source_lighting, enclosed_light, interior_volumes: true, ..ShaderFeatures::NONE
    };
    let paths = with_shader_features(f, crate::rt_path_trace::shader_source);
    let mut src = String::from(r#"
struct Light { key_dir: vec4f, sh: array<vec4f, 3> }
struct Volume { seal_sun: f32 }
var<private> look: Light;
var<private> blocked: bool;
var<private> sealed: bool;
fn rt_iv_eval(p: vec3f) -> Volume { return Volume(select(0., 1., sealed)); }
fn rt_sun_visible(p: vec3f, d: vec3f, reach: f32) -> f32 { return select(1., 0., blocked); }
"#);
    for name in ["rt_solar_transmission", "pt_key_light"] {
        let body = &paths[paths.find(&format!("fn {name}(")).unwrap()..];
        src += &body[..body.find("\n}").unwrap() + 2];
        src += "\n";
    }
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = 2u * (id.x + 3u * id.y);
    look.key_dir = vec4f(0., .8, .6, .5 * f32(id.x));
    look.sh[2].w = select(0., .75, id.y == 2u);
    blocked = id.y == 1u;
    sealed = id.y == 3u;
    let cosine = pt_key_light(vec3f(0.), look.key_dir.xyz, 80., .8);
    results[i] = vec4f(cosine, look.key_dir.w, f32(id.y), 1.);
    results[i+1u] = vec4f(0.);
}
"#;
    src
}

#[test]
fn source_response_gpu_path_key_strength_and_shadow() {
    for enabled in [false, true] {
        for enclosed in [false, true] {
            check_path_key(enabled, enclosed);
        }
    }
}

fn check_path_key(enabled: bool, enclosed: bool) {
    let Some(rows) = read_grid(path_key_source(enabled, enclosed), 3, 4) else { return };
    for (i, r) in rows.iter().enumerate() {
        let strength = 0.5 * (i % 3) as f32;
        let expected = match i / 3 {
            1 if enabled && strength == 0. => 0.8,
            3 if !enabled && !enclosed => 0.8 * strength,
            1 | 3 => 0.,
            2 if enabled => 0.2,
            _ if enabled => 0.8,
            _ => 0.8 * strength,
        };
        assert_eq!(&r[1..4], &[strength, (i / 3) as f32, 1.]);
        assert!((r[0] - expected).abs() < 1e-6, "key {enabled} enclosure {enclosed} lane {i}: {r:?} vs {expected}");
    }
}

// Hold the outdoor lighting and radiance constant while the eye goes
// through an entrance. Invoke both production clamps on the same sample.
fn source_gain_probe() -> String {
    fn body<'a>(module: &'a str, name: &str) -> &'a str {
        let src = &module[module.find(&format!("fn {name}(")).unwrap()..];
        &src[..src.find("\n}").unwrap() + 2]
    }
    let f = ShaderFeatures {
        source_lighting: true, screen_gi: true, aaa_buildings: crate::look::AAA_BRDF,
        ..ShaderFeatures::ALL
    };
    let (gi, city) = with_shader_features(f, || (crate::look::ao_shader_source(), crate::look::city_shader_source()));
    let night = &city[city.find("if (night_b > 0.001) {").unwrap()..];
    let night = &night[..night.find("\n        }\n    }").unwrap() + "\n        }".len()];
    let mut src = String::from(r#"
struct Rig {
    key: vec4f, sh: array<vec4f, 9>, sun: vec4f, hemi_sky: vec4f,
    hemi_ground: vec4f, ambient: vec4f, rim: vec4f,
}
var<private> look: Rig;
var<private> SF_GLOBAL_GI: bool;
const SF_PHOTOREAL = false;
const LK_PI = 3.14159265;
const GI_MAX_DIFFUSE_ALBEDO = 1.;
const AO_RADIANCE_CAP = 4.;
const ao_hdr_in = 0u;
var<private> sample_rgb: vec3f;
fn read_sample(h: u32, sp: vec2i, mip: i32) -> vec4f { return vec4f(sample_rgb, 1.); }
fn lk_smooth(a: f32, b: f32, x: f32) -> f32 { return smoothstep(a, b, x); }
"#);
    for name in ["lk_bounce_scale", "gi_luma", "gi_radiance"] {
        src += &body(&gi, name).replace("textureLoad(", "read_sample(");
        src += "\n";
    }
    src += r#"
fn result(scale: f32) -> vec4f {
    look.sh[3].w = scale;
    let g = gi_radiance(vec2i(0), vec2i(1), true, 1.);
    let ao4 = vec4f(g, 1.);
    let diffuse = vec3f(.5);
    let night_b = 1.;
    var bounce = g * diffuse;
"#;
    src += night;
    src += r#"
    return vec4f(g.r, bounce);
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    look.key.w = array<f32,4>(0.25, 1., 4., 32.)[id.x];
    SF_GLOBAL_GI = id.y >= 4u;
    sample_rgb = vec3f(1., 0.5, 0.25) * array<f32,4>(0., .01, .5, 3.)[id.y % 4u];
    let i = 2u * (4u * id.y + id.x);
    results[i] = result(0.);
    results[i+1u] = result(1.);
}
"#;
    src
}

#[test]
fn source_transport_camera_gain_probe_validates() {
    let src = source_gain_probe();
    let module = wgpu::naga::front::wgsl::parse_str(&src)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
        .validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
}

#[test]
fn source_response_gpu_camera_gain_does_not_drive_bounce() {
    let Some(rows) = read_grid(source_gain_probe(), 4, 8) else { return };
    for (i, group) in rows.chunks_exact(4).enumerate() {
        let neutral = &group[1][..4];
        for row in group {
            for (a, b) in row[4..].iter().zip(neutral) {
                assert!((a - b).abs() <= 1e-6, "camera altered bounce {i}: {row:?} vs {neutral:?}");
            }
            if i % 4 == 0 {
                assert_eq!(row[4..], [0.; 4]);
            } else {
                assert!(row[5] > 0. && row[5] <= row[4] * 0.5 + 1e-6);
                assert!((row[6] - 0.5 * row[5]).abs() <= 1e-6);
                assert!((row[7] - 0.25 * row[5]).abs() <= 1e-6);
            }
        }
        if i % 4 == 3 {
            eprintln!("global={} camera sweep {group:?}", i >= 4);
            assert!(group[0][0] > 4. * group[3][0] && group[0][1] > 4. * group[3][1]);
        }
    }
}

// Unit-radiance environment after the ambient-volume samples. Each row
// sweeps the reflection from downward to upward and exercises the minimum
// shares for ordinary opaque, facade, window and glass reflections.
fn source_ground_fixture(enclosed_light: bool) -> String {
    let features = ShaderFeatures { enclosed_light, occluder_light: true, ..ShaderFeatures::NONE };
    let ambient = with_shader_features(features, || sf_select(crate::wgsl!("ambient.wgsl")));
    let mut src = format!("const OL_MIN_STREET_SKY: f32 = {};\n", eo_look::occluder::MIN_STREET_SKY);
    src += r#"
struct AmbGround { g: vec4f, w: f32 }
var<private> amb_vg: f32;
const AMB_OCCLUDER = 1.;
fn amb_ol_on() -> bool { return true; }
"#;
    for name in ["amb_vis", "amb_reflection", "amb_env_weight", "amb_closed_ground"] {
        if name == "amb_closed_ground" && !enclosed_light { continue; }
        let start = ambient.find(&format!("fn {name}(")).unwrap();
        let end = start + ambient[start..].find("\n}").unwrap() + 2;
        src.push_str(&ambient[start..end]);
        src.push('\n');
    }
    src += r#"
@group(0) @binding(0) var<storage,read_write> meter: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let y = f32(id.x) * 0.125 - 1.;
    let r = vec3f(sqrt(max(0., 1. - y*y)), y, 0.);
    var c = vec4f(0.);
    var g = AmbGround(vec4f(0.), 1.);
    switch id.y {
        case 1u: { c = vec4f(.5, 0., .5, 0.); }
        case 2u: { amb_vg = .25; }
        case 3u: { g.g = vec4f(.5, 0., -.5, 0.); }
        case 4u: { g.w = 0.; }
        case 5u: { g.w = .75; }
        case 6u: { c = vec4f(.005, 0., .005, 0.); }
        case 7u: { g.w = .5; g.g.x = .005; }
        default: {}
    }
    var closed = 0.;
"#;
    if enclosed_light {
        src += "    closed = amb_closed_ground(c, g, id.y == 8u);\n";
    }
    src += r#"
    let aw = amb_reflection(c,r);
    let i = 2u * (17u * id.y + id.x);
    meter[i] = vec4f(amb_env_weight(aw.x, y, 0., closed), amb_env_weight(aw.x, y, .10, closed),
                     amb_env_weight(aw.x, y, .14, closed), amb_env_weight(aw.x, y, .45, closed));
    meter[i+1u] = vec4f(aw, closed, y);
}
"#;
    src
}

#[test]
fn source_response_gpu_reflection_needs_visible_ground() {
    for enabled in [false, true] {
        let Some(rows) = read_grid(source_ground_fixture(enabled), 17, 9) else { return };
        for (i, row) in rows.iter().enumerate() {
            let case = i / 17;
            let t = (i % 17) as f32 / 16.;
            let sky = match case { 1 => t, 6 => t * 0.01, _ => 0. };
            let blocked = if enabled { [1., 0., 0., 0., 0., 0.75, 0.5, 0.25, 0.][case] } else { 0. };
            assert!((row[6] - blocked).abs() < 1e-6);
            assert!((row[5] - (t - sky)).abs() < 1e-6, "changed occluder, {i}");
            for (k, floor) in [0., 0.10, 0.14, 0.45].into_iter().enumerate() {
                let expected = (1. - floor) * sky + (1. - blocked) * (1. - t * (1. - floor));
                assert!((row[k] - expected).abs() < 1e-6, "{enabled} row {i}, {floor}: {row:?} vs {expected}");
            }
        }
        eprintln!("enclosed={enabled} down={:?} horizontal={:?} up={:?}", rows[0], rows[8], rows[16]);
    }
}

fn light_function<'a>(module: &'a str, name: &str) -> &'a str {
    let start = module.find(&format!("fn {name}(")).unwrap();
    let end = start + module[start..].find("\n}").unwrap() + 2;
    &module[start..end]
}

// Follow the actual single-probe and grid decisions on an opaque wall.
// Red is the assumed outdoor radiance, blue is a captured local source.
fn source_probe_sample_fixture(unified: bool) -> String {
    let f = ShaderFeatures {
        aaa_buildings: crate::look::AAA_BRDF, enclosed_light: true, unified_reflect: unified, ..ShaderFeatures::NONE
    };
    let (city, ambient) = with_shader_features(f, || (
        sf_select(crate::wgsl!("look_light.wgsl")), sf_select(crate::wgsl!("ambient.wgsl"))
    ));
    let mut src = String::from(r#"
const SF_HOUSE = false;
const SF_AAA_BRDF = true;
const SF_AAA_CLOUD_REFL = false;
const SF_GLASS_RT = false;
const ENV_LOCAL_PROBE = 1;
const REFL_MIRROR = 1;
struct Look { cam_pos: vec4f }
var<private> look: Look;
fn lk_luma(a: vec3f) -> f32 { return dot(a, vec3f(.2126,.7152,.0722)); }
fn lk_phys_sky(d: vec3f) -> vec3f { return vec3f(1.,0.,0.); }
fn aaa_sky_with_clouds(d: vec3f,l: f32) -> vec3f { return lk_phys_sky(d); }
fn aaa_building_env(d: vec3f,l: f32,p: vec3f,n: vec3f,b: bool) -> vec3f { return lk_phys_sky(d); }
const ENV_INTERIOR_FLOOR = 2;
const LK_PI = 3.14159265359;
const OL_MIN_STREET_SKY = .02;
const AMB_OCCLUDER = 1.;
const glass = false;
struct Material { env: i32 }
struct Grid { cover: f32 }
var<private> single_live: bool;
var<private> room_radiance: vec3f;
fn amb_ol_on() -> bool { return true; }
fn fa_probe_on() -> bool { return single_live; }
fn lk_phys() -> f32 { return 1.; }
fn lk_smooth(a: f32, b: f32, x: f32) -> f32 { return smoothstep(a,b,x); }
fn lk_sh(d: vec3f) -> vec3f { return vec3f(LK_PI,0.,0.); }
fn lk_sky_sample(d: vec3f) -> vec3f { return vec3f(1.,0.,0.); }
fn transport_fast() -> bool { return true; }
fn fa_probe_lod(x: f32) -> f32 { return x; }
fn fa_probe_sample(d: vec3f, l: f32) -> vec3f { return vec3f(0.,0.,1.); }
fn fa_glazing(d: vec3f, p: vec3f, l: f32) -> vec3f { return vec3f(0.); }
fn pg_reflect(g: Grid, d: vec3f, p: vec3f, l: f32, b: bool) -> vec3f { return vec3f(0.,0.,1.); }
"#);
    for name in ["lk_sky_spec", "lk_surface_sky"] {
        src.push_str(light_function(&city, name));
        src.push('\n');
    }
    src += &format!("const SF_UNIFIED_REFLECT = {unified};\n");
    if unified {
        src += light_function(&city, "lk_unified_env");
        src += "\n";
    }
    for name in ["amb_vis", "amb_reflection", "amb_env_weight", "amb_before_probe"] {
        src.push_str(light_function(&ambient, name));
        src.push('\n');
    }
    src += r#"
@group(0) @binding(0) var<storage,read_write> meter: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let s = Material(0);
    let r = vec3f(1.,0.,0.);
    let world = vec3f(0.);
    let av = vec4f(0.);
    let lk_closed_ground = 1.;
    let ng = r;
    let ur_cls = REFL_MIRROR;
    let rough = array<f32,5>(.8,.15,.325,.499,.5)[id.y];
    single_live = i == 1u;
    let pg = i >= 2u;
    let pgs = Grid(array<f32,6>(0.,0.,0.,.0001,.5,1.)[i]);
"#;
    let start = city.find("let sharp = 1.0 - lk_smooth(0.15, 0.5, rough);").unwrap();
    let end = city[start..].find("// glossy (wet) ground reflects").unwrap();
    src += &city[start..start + end];
    if unified {
        src += "    let ur_outdoor = true; let lk_rt_opaque_cov = false; let lk_rt_blend_cov = false;\n";
        let start = city.find("let u_blend = select(").unwrap();
        let end = city[start..].find("\n    }").unwrap() + "\n    }".len();
        src += &city[start..start + end];
    }
    src += r#"
    let j = 2u * (6u * id.y + i);
    let w = amb_env_weight(amb_reflection(av,r).x, r.y, 0., lk_base_closed);
    meter[j] = vec4f(rad * w, w);
    meter[j+1u] = vec4f(rad,lk_base_closed);
}
"#;
    src
}

#[test]
fn source_response_gpu_probe_reads_exempt_only_captured_radiance() {
    for unified in [false, true] {
        let Some(rows) = read_grid(source_probe_sample_fixture(unified), 6, 5) else { return };
        for (i, row) in rows.iter().enumerate() {
            assert!(row[0].abs() < 1e-7, "outdoor leak at {unified} {i} {row:?}");
            if !unified {
                let rough = [0.8_f64, 0.15, 0.325, 0.499, 0.5][i / 6];
                let x = ((rough - 0.15) / 0.35).clamp(0., 1.);
                let sharp = (1. - x * x * (3. - 2. * x)) as f32;
                let expected = [0.,0.5*sharp,0.,0.00005,0.25,0.5][i % 6];
                assert!((row[2]-expected).abs() < 2e-7, "{i} {row:?} vs {expected}");
            } else if i == 7 || i == 11 {
                assert!(row[2] > 0.1, "lost captured probe at {i} {row:?}");
            }
        }
    }
}

fn source_pool_fixture(enabled: bool) -> String {
    let f = ShaderFeatures { source_lighting: enabled, lamp_units: true, ..ShaderFeatures::NONE };
    let (city, local) = with_shader_features(f, || (
        sf_select(crate::wgsl!("look_light.wgsl")), sf_select(crate::wgsl!("sky_light.wgsl"))
    ));
    let mut src = format!("const LU_BIT = {}u;\n", crate::sky::SKY_LAMP_UNITS_BIT);
    src += r#"
const LU_ON = true;
const LK_PI = 3.14159265359;
const LK_LAMP_MAP_ORIGIN_M = 0.;
const LK_LAMP_MAP_TEXEL_M = 8.;
const LK_LAMP_MAP_SIZE = 3072.;
const EO_LIGHT_ENV_ACTIVE = false;
const EO_LIGHT_LOCAL_GAIN = 1.;
// (zero, a private's default, is neutral: `more.w` 0 reads as a gain of 1, no deck lamps)
struct Sky { flags: vec4u, eye: vec4f, cam_fwd: vec4f, cluster: vec4f, spare: vec4f, more: vec4f, lamps: vec4f, cloud3: vec4f, fog2: vec4f, extra: vec4f, atmo: vec4f }
struct Frame { copy_step: vec4f }
struct Material { albedo: vec3f }
struct ReceiverLight { kind: u32, pad: f32, dir: vec3f, size: f32, cos_outer: f32, cos_inner: f32 }
var<private> skyu: Sky;
struct Look { sun: vec4f }
var<private> look: Look;
var<private> frame: Frame;
var<private> sky_street_pool: vec4f;
fn lk_lamp_texel(uv: vec2f) -> f32 { return lk_lamp_channel(vec2f(1.,0.), skyu.flags.x); }
"#;
    for name in ["sky_dusk_lamp_share", "sky_lamp_type", "sky_night_hash", "sky_district_lamp"] {
        src.push_str(light_function(crate::wgsl!("sky_common.wgsl"), name));
        src.push(char::from(10));
    }
    let (_, road) = local.split_once("// shared road angle begin").unwrap();
    src += road.split_once("// shared road angle end").unwrap().0;
    // (`--city-lights`, off as a run without it) what `lk_far_street_light` names
    // beside its functions: the switch, the streets' lux and the arterials.
    let constant = |name: &str| {
        let start = city.find(&format!("const {name}")).unwrap();
        &city[start..start + city[start..].find(";\n").unwrap() + 2]
    };
    for name in ["CL_ON", "CL_LUX_STREET", "CL_LUX_ARTERIAL", "CL_ART_N", "CL_ART ="] {
        src.push_str(constant(name));
    }
    // (the switch of the painted light is look_common.wgsl's)
    let common = crate::wgsl!("look_common.wgsl");
    src.push_str(common.lines().find(|l| l.starts_with("const TRUE_SOURCES:")).unwrap());
    src.push(char::from(10));
    src.push_str(light_function(&city, "cl_arterial"));
    src.push('\n');
    src.push_str("var<private> lk_far_street_done: bool = false;\n");
    src.push_str("fn lk_list_reach() -> f32 { return 0.0; }\n");
    for name in ["lk_pool_share", "lk_lamp_channel", "lk_far_lamp", "lk_far_street_light"] {
        src.push_str(light_function(&city, name));
        src.push('\n');
    }
    src += r#"
@group(0) @binding(0) var<storage,read_write> meter: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let z = 295. + f32(id.x)*.25;
    skyu.cluster.y = 300.;
    skyu.cam_fwd.z = 1.;
    skyu.spare = vec4f(LK_PI);
    if (id.y == 1u) { frame.copy_step.z = 1.; }
    if (id.y == 2u || id.y == 4u) { skyu.flags.x = LU_BIT; }
    if (id.y == 3u) { skyu.spare.w = 0.; }
    // The first ten rows use unit light at nadir. Off-axis rows cross
    // the four shapes with three optics weights. Cover mapped and
    // transitioning lamps before and after atlas assignment, plus
    // unrelated slots and floor codes with the same fractional parts.
    let oblique = id.y >= 10u;
    let sample_id = max(id.y, 10u) - 10u;
    let form = sample_id % 4u;
    let tag = array<f32,10>(.25,.25,.25,.25,.25,-.75,1.25,0.,-1.,1.);
    let slots = array<f32,10>(-.75, .25, 1.25, -.625, .375, 1.375, 1., 1.5, -1023.75, -1023.625);
    let pad = select(tag[min(id.y,9u)], slots[sample_id / 12u], oblique);
    skyu.lamps.x = select(0., .5 * f32((sample_id / 4u) % 3u), oblique);
    skyu.atmo.y = -.2;
    look.sun.y = skyu.atmo.y;
    let s = Material(vec3f(1.));
    let emission = lk_far_street_light(vec3f(0.,0.,z), skyu.eye.xyz);
    let l = select(vec3f(0.,1.,0.), vec3f(sqrt(.4375),.75,0.), oblique);
    let axis = select(vec3f(0.,-1.,0.), -l, form == 3u);
    let kind = select(0u, 3u, select(id.y >= 5u, form != 0u, oblique));
    let li = ReceiverLight(kind, pad, axis, select(0., 2., form >= 2u), .625, .875);
    let ca = dot(-l, li.dir);
    let cine = false;
    var shape = 1.;
"#;
    // Exercise each actual shape gate, omitting the unrelated headlamp
    // branch. The lifted spot applies its share inside both optics lobes.
    let receiver = light_function(&local, "sky_local_lights_ao");
    let cobra = &receiver[receiver.find("if (li.kind == 0u) {").unwrap()..];
    let cobra = cobra.split_once("} else if (li.kind == 1u) {").unwrap().0;
    let spots = &receiver[receiver.find("} else if (li.kind >= 2u) {").unwrap()..];
    let spots = spots.split_once("if (SF_CAR_LAMPS").unwrap().0;
    let gates = [
        (cobra, "if (li.pad >= -1.0 && (fract(li.pad) == 0.25 || fract(li.pad) == 0.375)) { shape *= 1. - sky_street_pool.w; }"),
        (spots, "if (li.pad >= -1.0 && (fract(li.pad) == 0.25 || fract(li.pad) == 0.375)) { share = 1. - sky_street_pool.w; }"),
    ];
    assert_eq!(local.matches("1. - sky_street_pool.w").count(), if enabled { 2 } else { 0 });
    for (branch, guard) in gates {
        assert_eq!(branch.matches(guard).count(), usize::from(enabled));
        src += branch;
    }
    src += r#"
    }
    if (z > skyu.cluster.y || id.y == 1u || id.y == 2u) { shape = 0.; }
    var local_lit = vec3f(shape);
"#;
    let add = city.lines().find(|s| s.trim() == "local_lit += sky_street_pool.rgb * s.albedo;");
    assert_eq!(add.is_some(), enabled);
    if let Some(value) = add { src += value; src += "\n"; }
    src += r#"
    let i = (id.y * 33u + id.x) * 2u;
    meter[i] = vec4f(local_lit.r + emission.r, emission.r, shape, sky_street_pool.w);
    meter[i+1u] = vec4f(sky_street_pool.rgb,z);
}
"#;
    src
}

#[test]
fn source_response_gpu_street_pool_handoff_weights() {
    for on in [false, true] {
        let Some(rows) = read_grid(source_pool_fixture(on), 33, 10 + 10 * 3 * 4) else { return };
        let (rows, oblique) = rows.split_at(10 * 33);
        assert_eq!(oblique.len(), 10 * 3 * 4 * 33);
        for (i, row) in oblique.iter().enumerate() {
            let lamp = i / 33;
            let optics = ((lamp / 4) % 3) as f32 * 0.5;
            let tagged = lamp / 12 < 6;
            // At cos(theta)=.75 the cone is half open, the batwing gain
            // is 1 + 1.5 * (1 - .75^2). The tilted spot is on its own axis.
            let batwing = 1.65625;
            let direct = match lamp % 4 {
                0 => batwing * (0.5 + 0.5 * optics), // cobra
                1 => 0.5, // ordinary spot, no optics
                2 => 0.5 + (batwing - 0.5) * optics, // lifted road spot
                _ => 1., // lifted but tilted away from vertical
            };
            let start = if on { 4. } else { 12. };
            let t = (((i % 33) as f32 - start) / 16.).clamp(0., 1.);
            let w = t * t * (3. - 2. * t);
            let share = if on && tagged { 1. - w } else { 1. };
            let near = if i % 33 <= 20 { direct * share } else { 0. };
            let pool = if on { w } else { 0. };
            let emission = if on { 0. } else { w };
            let expected = [near + w, emission, near, pool, pool, pool, pool];
            for (channel, want) in expected.into_iter().enumerate() {
                assert!((row[channel] - want).abs() < 1e-6,
                    "source={on} lamp {lamp}, depth {}, channel {channel}: {row:?} vs {want}", row[7]);
            }
        }
        eprintln!("source={on} at 300m {:?} after {:?}",rows[20],rows[21]);
        if !on {
            assert!((rows[20][0]-1.5).abs() < 1e-6);
            continue;
        }
        for (i,row) in rows.iter().enumerate() {
            let expected = match i/33 {
                2 => 0.,
                3 | 4 if i%33 > 20 => 0.,
                7..=9 => {
                    let independent = if i%33 <= 20 { 1. } else { 0. };
                    assert_eq!(row[2], independent, "unrelated light was attenuated at {i}");
                    let t = ((i%33) as f32 / 16. - 0.25).clamp(0.,1.);
                    independent + t*t*(3.-2.*t)
                }
                _ => 1.,
            };
            assert!((row[0]-expected).abs()<1e-6 && row[1]==0., "{i}: {row:?}");
        }
    }
}

#[test]
fn source_transport_shader_fixtures_validate() {
    for enabled in [false, true] {
        for src in [
            night_fixture_source(enabled),
            source_ground_fixture(enabled),
            source_probe_sample_fixture(enabled),
            source_pool_fixture(enabled),
            dedicated_miss_source(enabled, false),
            dedicated_miss_source(enabled, true),
            path_key_source(enabled, true),
            path_key_source(enabled, false),
        ] {
            let shader = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all(),
            ).validate(&shader).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }
}

// A downward miss used to create a lamp from the day scale. An upward
// miss tests the independent enclosure guard against a unit sky.
fn dedicated_miss_source(source_lighting: bool, enclosed_light: bool) -> String {
    let features = ShaderFeatures {
        source_lighting, enclosed_light, rt_reflect: true, supermarket: true, interior_pbr: true,
        ..ShaderFeatures::NONE
    };
    let rays = with_shader_features(features, crate::rt_reflect::shader_source);
    let mut src = String::from(r#"
struct Light { light_scale: vec4f, key: vec4f, key_dir: vec4f, hemi_sky: vec4f, ambient: vec4f }
struct Refl { fwd: vec4f }
var<private> look: Light;
struct Interior { params: Light }
var<private> rt_int: Interior;
var<private> rr: Refl;
const LK_PI = 3.14159265359;
fn lk_luma(c: vec3f) -> f32 { return dot(c, vec3f(.2126,.7152,.0722)); }
fn rt_sh(n: vec3f) -> vec3f { return vec3f(0.); }
fn rt_in_interior_enclosure(p: vec3f) -> f32 { return 1.; }
// Dedicated interior also compiles the general volume branch. No other
// volume overlaps this fixture. The fallback sentinel below catches a miss.
struct OtherVolume { seal_sky: f32, ambient: vec3f, controls_sky: bool }
fn rt_iv_eval(p: vec3f) -> OtherVolume { return OtherVolume(0., vec3f(0.), false); }
"#);
    for name in ["rt_interior_k", "rt_interior_miss_radiance"] {
        let body = &rays[rays.find(&format!("fn {name}(")).unwrap()..];
        src += &body[..body.find("\n}").unwrap()+2];
        src += "\n";
    }
    if enclosed_light {
        let body = &rays[rays.find("fn rt_escape(").unwrap()..];
        src += &body[..body.find("\n}").unwrap() + 2];
        src += "\n";
    }
    let miss = &rays[rays.find("fn rr_eval_miss(").unwrap()..];
    src += &miss[..miss.find("    var rad = rr_miss_sky(").unwrap()];
    src += r#"
    return vec4f(vec3f(1.), -1.);
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    rr.fwd.w = 80.;
    rt_int.params.light_scale = vec4f(0.);
    results[0] = rr_eval_miss(vec3f(0.), vec3f(0.,1.,0.), vec3f(0.), vec3f(0.,-1.,0.), 0.5, 1.);
    results[1] = rr_eval_miss(vec3f(0.), vec3f(0.,1.,0.), vec3f(0.), vec3f(0.,1.,0.), 0.5, 1.);
}
"#;
    src
}

#[test]
fn source_response_gpu_dedicated_room_miss_needs_a_source() {
    for enabled in [false, true] {
        for enclosed in [false, true] {
            let Some(rows) = read_grid(dedicated_miss_source(enabled, enclosed), 1, 1) else { return };
            let expected = if enabled || enclosed { 0. } else { 1.01 * 0.022 * 0.75 * 8. / std::f32::consts::PI };
            assert!((rows[0][0] - expected).abs() < 1e-6);
            assert_eq!(rows[0][3], 80., "must exercise the enclosure miss");
            let up = if enclosed { [0., 0., 0., 80.] } else { [1., 1., 1., -1.] };
            assert_eq!(&rows[0][4..], &up, "upward ray requires enclosure visibility");
        }
    }
}

/// The fixture composes on its own (no adapter): a new name in `aaa_building_env` shows here.
#[test]
fn source_response_night_fixture_validates() {
    for source_lighting in [false, true] {
        let src = night_fixture_source(source_lighting);
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }
}

#[test]
fn source_response_gpu_night_reflections_need_incident_light() {
    const LANES: usize = 17;
    let mut baseline: Vec<[f32; 8]> = Vec::new();
    for source_lighting in [false, true] {
        let Some(rows) = read_grid(night_fixture_source(source_lighting), LANES as u32, 3) else { return };
        for (view, lanes) in rows.chunks_exact(LANES).enumerate() {
            let gain = [0.25, 1., 4.][view];
            eprintln!("source_lighting={source_lighting} gain={gain} [raster RGB, LUT count, RT RGB, gain] sky={:?} skyline={:?} pane={:?} airglow={:?}",
                lanes[0], lanes[2], lanes[7], lanes[11]);
            for row in lanes {
                assert!(row.iter().all(|x| x.is_finite() && *x >= 0.));
                assert_eq!(row[3], 0., "inactive sky textures were sampled");
                assert_eq!(row[7], gain);
            }
            for c in 0..3 {
                let ground = (c + 1) as f32 * 0.282095 / std::f32::consts::PI;
                for i in [12, 13, 14] {
                    let expected = ground * if i == 14 { 0.5 } else { 1. };
                    let row = lanes[i];
                    assert!((row[c] - expected).abs() < 1e-6, "regional raster {i}: {row:?}");
                    assert!((row[c + 4] - row[c]).abs() < 1e-6, "regional miss {i}: {row:?}");
                }
                // The SF ground lobe keeps its original night and day tints.
                for (i, tint) in [(15, [0.42, 0.56, 0.88]), (16, [0.62, 0.68, 0.76])] {
                    assert!((lanes[i][c + 4] - ground * tint[c]).abs() < 1e-6, "SF miss {i}, channel {c}");
                }
                for ch in [c, c + 4] {
                    for i in [0, 1, 2, 7] {
                        if source_lighting {
                            assert_eq!(lanes[i][ch], 0., "night lane {i}, channel {ch}, gain {gain}");
                        } else {
                            assert!(lanes[i][ch] > 1e-6, "missing negative control {i}, {ch}, {gain}");
                        }
                    }
                    assert!(lanes[4][ch] > 0. && lanes[5][ch] > 0., "day sky/key disappeared");
                    if source_lighting {
                        for i in [8, 9] {
                            assert_eq!(lanes[i][ch], 0., "day without a source in lane {i}");
                        }
                        let sky = [0.04, 0.02, 0.01][c];
                        assert!((lanes[3][ch] - sky).abs() < 1e-6);
                        assert!((lanes[10][ch] - 2. * sky).abs() < 1e-6);
                        assert!(lanes[11][ch] > 0., "real airglow disappeared");
                        for i in [4, 5] {
                            assert!((lanes[i][ch] - baseline[view * LANES + i][ch]).abs() < 1e-6);
                        }
                        // Probe geometry weight for glass and transmission through
                        // a two-interface F0 = 0.04 pane at normal incidence.
                        let emit = [0.25, 0.5, 1.][c];
                        let k = if ch < 4 { 0.52 } else { 12. / 13. };
                        assert!((lanes[6][ch] - k * emit).abs() < 1e-6);
                        for i in 0..LANES {
                            assert!((lanes[i][ch] - rows[i][ch]).abs() < 1e-6, "gain changed lane {i}");
                        }
                    }
                }
            }
        }
        if !source_lighting {
            assert!(rows[2][4] > rows[2 * LANES + 2][4] * 10., "legacy exposure coupling not exercised");
            baseline = rows;
        }
    }
}
