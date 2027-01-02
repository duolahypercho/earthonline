fn streak_fixture(source_lighting: bool, atlas: bool, car: bool) -> String {
    fn block(text: &str, marker: &str) -> String {
        let start = text.find(marker).unwrap_or_else(|| panic!("missing {marker}"));
        let rest = &text[start..];
        rest[..rest.find("\n}").unwrap() + 2].to_string() + "\n"
    }
    assert_eq!(crate::sky_reflect::LAMP_KIND, 64);
    let f = ShaderFeatures {
        source_lighting, photoreal: true, interior_volumes: atlas, ..ShaderFeatures::NONE
    };
    let sky = with_shader_features(f, || sf_select(crate::wgsl!("sky_light.wgsl")));
    let mut src = block(crate::wgsl!("sky_light_core.wgsl"), "struct SkyLight {");
    src += r#"
@group(0) @binding(0) var<storage, read_write> samples: array<f32>;
@group(0) @binding(1) var lx_light_shadow_atlas: texture_depth_2d_array;
@group(0) @binding(2) var lk_shadow_cmp: sampler_comparison;
@group(0) @binding(3) var lk_ao: texture_2d<f32>;
var<private> lx_light_shadow_table: array<vec4f, 6>;
struct Rig { lights: vec4u, night: vec4f, eye: vec4f, cluster: vec4f, res: vec4f, more2: vec4f, flags: vec4u }
var<private> skyu: Rig;
var<private> sky_clusters: array<u32, 67>;
var<private> sky_lights: array<SkyLight, 1>;
const SKY_CLUSTER_CAP = 64u;
const LK_PI = 3.14159265359;
const SF_PHOTOREAL = true;
const SF_WET_OPTICS = true;
const SF_STANDING_WATER = false;
const TRUE_SOURCES = false;
const SKY_TRUE_STREAK_ALPHA = 0.05;
fn sky_film_cover(w: f32) -> f32 { return w; }
const SKY_W2_FULL = false;
const SKY_WR_FULL = false;
const SKY_W2_RING_LOBE = vec2f(0.);
const sky_w2_ring = 0.;
const sky_w2_pud_alpha = 0.;
const sky_wr_alpha_k = 1.;
const sky_streak_pud = 1.;
const sky_streak_w = 1.;
fn sky_ls_lamps() -> u32 { return 0u; }
fn st_noise(p: vec2f) -> f32 { return 0.; }
// The fixture only needs the street, headlight and dedicated tail paths.
const SF_CAR_LAMPS = false;
const SF_REAR_LAMP_KIND = 8u;
const SF_SIGNAL_SPILL = false;
const SF_REAR_LAMPS = false;
const NT_SIGNAL_KIND = 6u;
const NT_REAR_KIND = 7u;
const NT_REAR_V = 1.;
const NT_REAR_H = 1.;
const NT_SIGNAL_V = 1.;
const NT_SIGNAL_H = 1.;
fn nt_lobe(l: vec3f, d: vec3f, a: f32, b: f32) -> f32 { return 0.; }
fn sf_rear_lamp_shape(l: vec3f, d: vec3f) -> f32 { return 0.; }
// (only with TRUE_SOURCES, off here; head_lamp.rs has its own tests)
fn sf_head_lamp_shape(l: vec3f, d: vec3f) -> f32 { return 0.; }
"#;
    src += crate::light_shadow::use_wgsl(atlas).split_once("fn ls_led(").unwrap().0;
    for line in sky.lines().filter(|s| [
        "const SKY_CINE_COBRA_", "const SKY_CINE_BEAM_", "const SKY_CINE_SRC_",
        "const SKY_CINE_STREAK_", "const SKY_CINE_PUDDLE_ALPHA:", "const SKY_HEAD_STRAY",
        "const SKY_NEON_KIND:", "const SKY_STREAK_CAP:",
    ].iter().any(|k| s.starts_with(*k))) {
        src += line;
        src += "\n";
    }
    for name in ["sky_cine_cobra", "sky_head_glare", "sky_cine_low_beam", "sky_cine_film", "sky_streak_cone"] {
        src += &block(&sky, &format!("fn {name}("));
    }
    if source_lighting {
        src += &block(&sky, "fn sky_streak_window(");
    }
    if atlas {
        let rooms = &crate::interior_volumes::WGSL;
        src += &block(rooms, "struct IvLightReceiver {");
        src += &block(rooms, "fn iv_receives_lamp(");
        src += "fn iv_lamp_shares(r: i32, parts: u32, p: vec3f, pos: vec3f, tube: bool) -> bool { return true; }\n";
    }
    src += &block(&sky, "fn sky_cine_streaks(");
    if car {
        // Use the same global streak list for both receivers. The test controls
        // room visibility and isolates the lamp term from the two different BRDFs.
        let draw = with_shader_features(f, || sf_select(crate::wgsl!("agents_draw.wgsl")));
        src = src.replace("const TRUE_SOURCES = false;", "const TRUE_SOURCES = true;");
        src += &format!("const SF_SOURCE_LIGHTING = {source_lighting};\n");
        src += r#"
const SF_CAR_REFLECTIONS = true;
const SKY_CINE_FULL = true;
const SKY_LIGHTS = 1u;
const SKY_CINEMATIC = 2u;
fn sky_on(flags: u32, mask: u32) -> bool { return true; }
struct Frame { copy_step: vec4f }
var<private> frame: Frame;
struct Look { key: vec4f }
var<private> look: Look;
fn lk_luma(a: vec3f) -> f32 { return a.x; }
fn lk_ggx(n: vec3f, v: vec3f, l: vec3f, f0: vec3f, r: f32) -> vec3f { return vec3f(1.); }
"#;
        if atlas {
            src += r#"
fn iv_air(world: vec3f, n: vec3f) -> vec3f { return world; }
fn iv_light_receiver(world: vec3f, enabled: bool) -> IvLightReceiver {
    return IvLightReceiver(world, -1, 0u, enabled);
}
"#;
        }
        for line in draw.lines().filter(|s| s.starts_with("const AG_CAR_FAR_") || s.starts_with("const AG_CAR_LAMP_WHITE:")) {
            src += line;
            src += "\n";
        }
        src += &block(&draw, "fn ag_car_far_lights(");
    }
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let index = id.z * arrayLength(&samples) / 2u + id.x * 8u + id.y;
    let i = id.z * 8u + id.y;
    let world = vec3f(0.);
    let n = vec3f(0.,1.,0.);
    let v = vec3f(0.,0.6,-0.8);
    let x = -1.26 + f32(id.x) * 0.04;
    let depth = select(select(5., 0.25, i == 13u), 10., i == 14u);
    lx_light_shadow_table[0] = vec4f(1.,1.,128.,1.);
    lx_light_shadow_table[1] = vec4f(1.,0.,0.,0.);
    lx_light_shadow_table[2] = vec4f(0.,-0.8,0.6,0.);
    lx_light_shadow_table[3] = vec4f(0.,-0.6,-0.8,depth);
    lx_light_shadow_table[4] = vec4f(1.,1.,x,0.);
    lx_light_shadow_table[5] = vec4f(1.,9.,select(1.,0.,i==4u),0.015625);
    if (i == 15u) {
        samples[index] = ls_light_visibility(0u, world, n);
        return;
    }
    skyu.res = vec4f(vec2f(textureDimensions(lk_ao)),0.,0.);
    skyu.lights = vec4u(1u);
    skyu.night = vec4f(select(0.,1.,i==10u));
    sky_clusters[65] = 1u;
    var li: SkyLight;
    li.pos = vec3f(0.,3.,4.);
    li.dir = vec3f(0.,-0.6,-0.8);
    li.cos_inner = 0.95;
    li.cos_outer = 0.;
    li.color = vec3f(1.,0.7,0.3);
    li.intensity = select(25.,0.,i==1u);
    li.size = 0.04;
    li.range = 10.;
    li.kind = 3u;
    li.pad = 1.;
    switch (i) {
        case 2u: { li.pad = -1.; }
        case 3u: { li.pad = 2.; }
        case 6u: { li.range = 5.; }
        case 7u, 10u: { li.range = 4.; }
        case 8u: { li.range = 0.; li.pad = 0.; li.kind = 64u; }
        case 9u: { li.range = 0.; }
        case 11u: { li.kind = 1u; }
        case 12u: { li.pad = 0.; }
        default: {}
    }
    sky_lights[0] = li;
    let le_st = 1.;
    let is_thin_glass_loc = i == 5u;
    let lamp_air = world;
    let lamp_room = -1;
    let lamp_parts = 0u;
    var out = vec3f(0.);
"#;
    src += sky.lines().find(|s| s.contains("out = out + sky_cine_streaks(")).unwrap();
    src += "\n    samples[index] = out.r;\n}\n";
    src
}

#[test]
fn reflection_lamps_keep_their_cone_storey_and_room_in_both_loops() {
    use crate::wgsl_cpu::{Shader, V};

    for source in [false, true] {
        for rooms in [false, true] {
            let src = streak_fixture(source, rooms, true);
            let m = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            let mut shader = Shader::new(m);
            shader.stub("sky_cine_film", V::F(1.));
            let V::L(mut rig) = shader.zeros("Rig") else { unreachable!() };
            rig[0] = V::L(vec![V::U(1); 4]);
            shader.store(&shader.global("skyu"), V::L(rig));
            let mut cluster = vec![V::U(0); 67];
            cluster[65] = V::U(1);
            shader.store(&shader.global("sky_clusters"), V::L(cluster));
            let sample = |shader: &Shader, kind, size, cone: [f32; 2], facing: f32, pad| {
                let pos = V::vec(&[0., 3., 4.]);
                let axis = V::vec(&[0., -0.6 * facing, -0.8 * facing]);
                let lamp = V::L(vec![pos, V::F(25.), V::vec(&[1.; 3]), V::F(10.), axis,
                    V::F(cone[0]), V::F(cone[1]), V::U(kind), V::F(size), V::F(pad)]);
                shader.store(&shader.global("sky_lights"), V::L(vec![lamp]));
                let mut args = vec![V::vec(&[0.; 3]), V::vec(&[0., 1., 0.]), V::vec(&[0., 0.6, -0.8])];
                let mut wet = args.clone();
                wet.push(V::B(false));
                if rooms { wet.push(V::L(vec![V::vec(&[0.; 3]), V::I(-1), V::U(0), V::B(true)])); }
                args.extend([V::vec(&[0.04; 3]), V::F(0.1)]);
                let film = shader.call("sky_cine_streaks", wet).unwrap();
                let paint = shader.call("ag_car_far_lights", args).unwrap();
                [film.list()[0].f(), paint.list()[0].f()]
            };
            let base = sample(&shader, 2, 0.015, [0., 0.6], 1., 0.);
            assert!(base.iter().all(|v| *v > 0.));
            assert_eq!(sample(&shader, 2, 0.015, [0., 0.6], -1., 0.), [0.; 2]);
            assert_eq!(sample(&shader, 3, 0., [0.17, 0.87], -1., 0.), [0.; 2]);
            assert!(sample(&shader, 3, 2., [0.17, 0.87], -1., 0.).iter().all(|v| *v > 0.));
            for cone in [[-2., -1.], [-2., -1.5], [0., 0.]] {
                assert_eq!(sample(&shader, 2, 0., cone, -1., 0.), base);
            }
            for kind in [4, 11] {
                assert!(sample(&shader, kind, 0.5, [-0.3, 0.45], 1., -1000.).iter().all(|v| *v > 0.));
                assert_eq!(sample(&shader, kind, 0.5, [-0.3, 0.45], 1., -999.), [0.; 2]);
            }
            if rooms {
                shader.stub("iv_lamp_shares", V::B(false));
                assert_eq!(sample(&shader, 2, 0.015, [0., 0.6], 1., 0.), [0.; 2]);
                assert_eq!(sample(&shader, 11, 0.5, [-0.3, 0.45], 1., 0.), [0.; 2]);
            }
        }
    }
}

// Reuse the depth strip from the cascade tests. Running the actual wet
// loop and PCF lookup keeps the negative control on the same GPU and atlas.
#[test]
fn source_wet_streak_gpu_respects_visible_lamp_power_and_atlas_coverage() {
    let source = |lighting, atlas| streak_fixture(lighting, atlas, false);
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP wet streak GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let before = shadow_strip(&ctx, source(false, true));
    let after = shadow_strip(&ctx, source(true, true));
    let no_atlas = shadow_strip(&ctx, source(true, false));
    // At the reflected direction H=N, with a smooth puddle and a spot
    // subtending radius 0.3 / (2 * 5), the film BRDF simplifies to this.
    let a = 0.006 + 0.3 / 10.;
    let fresnel = 0.02 + 0.98 * 0.4_f32.powi(5);
    let peak = fresnel / (4. * std::f32::consts::PI * a * a * f32::hypot(0.8 * a, 0.6));
    let window = |range: f32| (1. - (5. / range).powi(4)).max(0.).powi(2);
    let close = |a: f32, b: f32| {
        assert!((a-b).abs() < 0.0001 * b.abs().max(1.), "{a} != {b}");
    };
    // Left side is blocked, right side is clear. The atlas rim fades
    // back to unoccluded, then the lookup returns its outside value.
    close(after.1[14][7], 0.);
    close(after.1[50][7], 1.);
    close(after.1[0][7], 1.);
    assert!((0.1..0.95).contains(&after.1[8][7]));
    for j in 0..64 {
        let visibility = after.1[j][7];
        close(before.0[j][0], peak);
        close(before.0[j][7], peak);
        assert!(before.1[j][0] > 0. && before.1[j][3] > 0.);
        for i in 0..15 {
            let get = |strip: &(Vec<[f32; 8]>, Vec<[f32; 8]>)| {
                if i < 8 { strip.0[j][i] } else { strip.1[j][i-8] }
            };
            let energy = match i {
                1 | 6 | 7 | 9 => 0.,
                8 => get(&before),
                10 => get(&before) * window(4. * 1.42),
                _ => get(&before) * window(10.),
            };
            let shadow = if matches!(i, 0 | 10 | 11) { visibility } else { 1. };
            close(get(&after), energy * shadow);
            close(get(&no_atlas), energy);
        }
    }
    eprintln!("wet streak blocked, open, fallback, off: {:.6} {:.6} {:.6} {:.6}",
        after.0[14][0], after.0[50][0], after.0[14][2], after.0[14][1]);
}

// Exercise the actual local-light attenuation and PCF code with identical
// light, geometry and AO. Only atlas scheduling and tile coverage change.
fn local_atlas_probe(features: ShaderFeatures, atlas: bool) -> String {
    let (sky, garage) = with_shader_features(features, || {
        (sf_select(crate::wgsl!("sky_light.wgsl")), crate::garage_lights::consts_wgsl())
    });
    let local = sky.split_once("fn sky_local_lights_ao(").unwrap().1;
    let start = local.find("if (LS_SHADER &&").unwrap();
    let branch = local[start..].split_once("\n        if (e > 0.0) {").unwrap().0;
    let core = crate::wgsl!("sky_light_core.wgsl");
    let light = &core[core.find("struct SkyLight {").unwrap()..];
    let mut src = light[..light.find("\n}").unwrap() + 2].to_string() + "\n";
    src += garage.lines().find(|s| s.starts_with("const GL_KIND:")).unwrap();
    src += r#"
@group(0) @binding(0) var<storage, read_write> samples: array<f32>;
@group(0) @binding(1) var lx_light_shadow_atlas: texture_depth_2d_array;
@group(0) @binding(2) var lk_shadow_cmp: sampler_comparison;
@group(0) @binding(3) var lk_ao: texture_2d<f32>;
var<private> lx_light_shadow_table: array<vec4f, 6>;
const SF_STATION_PATINA = false;
const GL_CINEMATIC = false;
"#;
    src += crate::light_shadow::use_wgsl(atlas).split_once("fn ls_led(").unwrap().0;
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let index = id.z * arrayLength(&samples) / 2u + id.x * 8u + id.y;
    let i = id.z * 8u + id.y;
    let world = vec3f(0.);
    let n = vec3f(0.,1.,0.);
    let x = -1.26 + f32(id.x) * 0.04;
    lx_light_shadow_table[0] = vec4f(1.,1.,128.,1.);
    lx_light_shadow_table[1] = vec4f(1.,0.,0.,0.);
    lx_light_shadow_table[2] = vec4f(0.,-0.8,0.6,0.);
    lx_light_shadow_table[3] = vec4f(0.,-0.6,-0.8,5.);
    lx_light_shadow_table[4] = vec4f(1.,1.,x,0.);
    lx_light_shadow_table[5] = vec4f(1.,9.,1.,0.015625);
    if (i == 15u) {
        samples[index] = ls_light_visibility(0u, world, n);
        return;
    }
    // Zero means the selection pass slept. Minus one means it ran and
    // left this same light unassigned. Positive one is the first tile.
    var li: SkyLight;
    li.kind = 4u;
    li.pos = vec3f(0.,3.,4.);
    li.pad = select(0., -1., i % 2u == 1u);
    li.cos_outer = -0.33;
    switch (i) {
        case 2u, 3u: { li.kind = GL_KIND; }
        case 4u, 5u: { li.kind = 11u; }
        case 6u, 7u: { li.kind = 11u; li.pad = 1.; }
        case 8u, 9u: { li.kind = 3u; }
        case 10u: { li.kind = 3u; li.pad = 1.; }
        case 11u: { li.kind = 1u; li.pad = 1.; }
        case 12u: { li.kind = 0u; li.pad = 1.; }
        case 13u: { li.kind = 2u; }
        case 14u: { li.kind = 0u; }
        default: {}
    }
    let is_neon = li.kind == 9u;
    let is_shop = li.kind == 4u && li.cos_outer >= 0.;
    let interior_diffuser = (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.;
    let int_pbr = true;
    let is_thin_glass_loc = i == 7u;
    let gl_soffit_wash = false;
    let ao = select(select(0.25, 0., id.x == 0u), 1., id.x == 63u);
    var e = 1.;
"#;
    src += branch;
    src += "\n    samples[index] = e;\n}\n";
    src
}

#[test]
fn source_local_atlas_shader_permutations() {
    for source_lighting in [false, true] {
        for (garage_lights, interior_volumes, supermarket) in [
            (false, false, false), (true, true, false), (true, false, true),
        ] {
            let src = local_atlas_probe(ShaderFeatures {
                source_lighting, garage_lights, interior_volumes, supermarket,
                ..ShaderFeatures::NONE
            }, true);
            let module = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all(),
            ).validate(&module).unwrap();
        }
    }
}

#[test]
fn source_local_atlas_gpu_unassigned_is_stable_and_mapped_lights_cast_shadows() {
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP local atlas GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let probe = |source_lighting, atlas| shadow_strip(&ctx, local_atlas_probe(ShaderFeatures {
        source_lighting, garage_lights: true, interior_volumes: true, ..ShaderFeatures::NONE
    }, atlas));
    let legacy = probe(false, true);
    let active = probe(true, true);
    let no_atlas = probe(true, false);
    let close = |a: f32, b: f32| assert!((a - b).abs() < 0.0001, "{a} != {b}");
    close(active.1[14][7], 0.);
    close(active.1[50][7], 1.);
    assert!((0.1..0.95).contains(&active.1[8][7]));
    for j in 0..64 {
        let ao = match j { 0 => 0., 63 => 1., _ => 0.25 };
        let tube = 1. - 0.68 * (1. - ao);
        let garage = 1. - 0.82 * (1. - ao);
        let visible = active.1[j][7];
        // Negative control: scheduling a different lamp changed this tube.
        close(legacy.0[j][0], tube);
        close(legacy.0[j][1], ao);
        close(legacy.1[j][0], 1.);
        close(legacy.1[j][1], ao);
        for i in 0..2 {
            close(active.0[j][i], tube);
            close(active.0[j][2 + i], garage);
            close(active.0[j][4 + i], ao);
            close(active.1[j][i], ao);
            close(no_atlas.0[j][i], tube);
            close(no_atlas.0[j][2 + i], garage);
            close(no_atlas.1[j][i], 1.);
        }
        close(active.0[j][6], ao * visible);
        close(active.0[j][7], ao); // mapped thin glass keeps the existing exception
        for i in 2..=4 { close(active.1[j][i], ao * visible); }
        close(active.1[j][5], ao); // other direct point light
        close(active.1[j][6], ao); // unassigned street lamp
    }
    eprintln!("tube skipped/unassigned legacy={:?} source={:?} garage={:?} blocked={} clear={}",
        &legacy.0[14][..2], &active.0[14][..2], &active.0[14][2..4],
        active.0[14][6], active.0[50][6]);
}

#[test]
fn standing_water_gpu_rejects_dry_beds_and_draining_slots() {
    let sky = crate::wgsl!("sky_light.wgsl");
    let start = sky.find("fn sky_impact_gain(").unwrap();
    let end = sky.find("fn sky_pool_gain(").unwrap();
    let end = end + sky[end..].find("\n}").unwrap() + 2;
    let mut src = format!(
        "const SP_POND_DRAIN_M: f32 = {};\nconst ST_INLET_DROP: f32 = {};\n{}",
        crate::street_pbr::POND_DRAIN_M, crate::street_pbr::GUTTER_DIP_M, &sky[start..end]
    );
    src += r#"
struct Weather { wet: vec4f }
var<private> skyu: Weather;
const SF_STANDING_WATER = true;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let grade = f32(id.x) * 0.05;
    skyu.wet = vec4f(1., 0., 8., 0.);
    let empty = sky_pool_gain(0.005);
    skyu.wet.y = 0.75;
    results[2u * id.x] = vec4f(empty, sky_pool_gain(-0.002), sky_pool_gain(0.), sky_pool_gain(0.00005));
    let shallow = sky_pool_gain(0.0005);
    let deep = sky_pool_gain(0.003);
    let pan = vec2f(0.3, 0.2);
    let head = sky_inlet_head(0.004, pan, grade);
    sky_inlet = vec2f(1., head);
    let drained = sky_pool_gain(0.003);
    let rising = head - sky_inlet_head(0.001, pan, grade);
    results[2u * id.x + 1u] = vec4f(shallow, deep, drained, rising);
}
"#;
    let Some(rows) = read_grid(src, 4, 1) else { return };
    for row in rows {
        assert_eq!(row[..4], [0.; 4], "empty, above water, shore, film");
        assert!(0. < row[4] && row[4] < row[5] && row[5] == 1.);
        assert_eq!(row[6], 0., "open grate");
        assert!(row[7] > 0., "more inflow raises the retained head");
    }
}
