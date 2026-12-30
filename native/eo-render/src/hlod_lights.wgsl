// stage 3, the far city's street lamps by night (hlod_lights.rs),
// appended to draw.wgsl and the look's WGSL. One point sprite per lamp of the
// citywide set (the sky slice's lamp placement), past the range where the
// frame's own lights draw their luminaires: a few pixels, the lamp's
// intensity spread over them so the energy reaching the eye is the lamp's
// (I / d^2 over the pixels it covers), times the fog's transmittance (three's
// range fog, the aerial path density as look_light has it), additive in the
// HDR target, tested against the city's depth.

struct FarLamp {
    pos: vec3<f32>,
    candela: f32,
    color: vec3<f32>,
    pad: f32,
};

struct FlParams {
    // x near (no sprite closer), y full (fade-in done), z sprite radius px, w on
    range: vec4<f32>,
    // x pixel metres per metre of depth (2 tan(fov/2) / height), y lamps
    px: vec4<f32>,
};

@group(2) @binding(0) var<storage, read> fl_lamps: array<FarLamp>;
@group(2) @binding(1) var<uniform> fl: FlParams;

// sf:LAMP_OWNERSHIP+
// (`--lamp-ownership`, with `--source-lighting`) one lens per lamp: the sky
// gather's bit for each static lamp whose near lens is the lamp's this frame
// (sky_lights.wgsl `lt_far_lens`: the lens, while it shows more of the lamp
// than this sprite; then this sprite, so the lamp is as bright as its
// brighter draw was before the switch).
@group(2) @binding(2) var<storage, read> fl_claims: array<u32>;

// The near gather marks individual source indices, not a distance band.
// The short binding has only the counts, reaches and bins when FX cannot run.
fn fl_has_core(index: u32) -> bool {
    let word = 138u + (index >> 5u); // after sky_lights.wgsl LT_HIST_WORD + 2 LT_BINS
    return word < arrayLength(&fl_claims) && (fl_claims[word] & (1u << (index & 31u))) != 0u;
}

// sf:end
struct FlOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) rad: vec3<f32>,
};

fn fl_corner(vi: u32) -> vec2<f32> {
    var k = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    return k[vi % 6u];
}

@vertex
fn far_lamp_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FlOut {
    var out: FlOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let lamps_on = skyu.night.x;
    if (fl.range.w < 0.5 || lamps_on <= 0.0 || !sky_on(skyu.flags.x, SKY_SPRITES)) {
        return out;
    }
    let l = fl_lamps[ii];
    let rel = l.pos - look.cam_pos.xyz;
    let d = length(rel);
    let z = dot(rel, look.cam_fwd.xyz);
    if (d < fl.range.x || z < 1.0) {
        return out;
    }
// sf:LAMP_OWNERSHIP+
    if (fl_has_core(ii)) { return out; }
// sf:end
    let fade = smoothstep(fl.range.x, fl.range.y, d);
    // The metres one pixel spans at this depth; the sprite's radius in metres.
    let px_m = z * fl.px.x;
    let r_m = fl.range.z * px_m;
    let right = normalize(cross(look.cam_fwd.xyz, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-6, 0.0, 0.0));
    let up = normalize(cross(right, look.cam_fwd.xyz));
    let c = fl_corner(vi);
    let p = l.pos + (right * c.x + up * c.y) * r_m;
    out.clip = frame.view_proj * vec4<f32>(p, 1.0);
    out.uv = c;
    // Radiance of the sprite: the lamp's intensity in render units over the
    // area its pixels cover (the Gaussian below, exp(-3 r^2), integrates to
    // pi (1 - e^-3) / 3 = 0.317 pi over the unit disc), with the fog's transmittance.
    // candela -> the rig's units (sky.rs: the lights' scale is lamp_k x lamps_on; lamp_k rides bloom_w2.z).
    var intensity = l.candela * skyu.bloom_w2.z * lamps_on;
    // (`--lamp-units`) each far lamp is a unit as the near gather draws it (its seed where it stands,
    // the same f32 position as the gather's record): off, failed or at its own output and colour bin.
    let units = SF_LAMP_UNITS && (skyu.flags.x & LU_BIT) != 0u;
    let seed = lu_seed_at(l.pos);
    intensity = intensity * lu_factor(seed, lamps_on, units);
    if (intensity <= 0.0) {
        return out;
    }
    var vd = z;
    if (skyu.flags.x != 0u) {
        let u = max(abs(l.pos.y - look.cam_pos.y) - 20.0, 0.0) / 400.0;
        if (u > 1e-2) {
            vd = vd * (1.0 - exp(-u)) / u;
        }
    }
    let trans = 1.0 - lk_smooth(look.fog.x, look.fog.y, vd);
    let area = 3.14159265 * r_m * r_m * 0.317;
    out.rad = ls_led(l.color) * lu_tint(seed, units) * (intensity / max(area, 1e-4)) * trans * fade; // (lighting, `--light-shadows`: SF's LED lamps; as given otherwise)
    // (`--lamp-optics`, natural_sky.rs `lamp_level`) compressed past 1.2 bloom thresholds so the
    // far lamp keeps its colour; a brighter one draws a little larger
    if (skyu.lamps.x > 0.0) {
        // no two street lamps look alike from far off: the city's own 18,500 are 3000 K LED
        // (SFPUC), others still high-pressure sodium (the share 0.3 is inferred), each at its own
        // strength, and a fifth are mostly behind a tree or a roof edge (inferred)
        if (skyu.fog2.z > 0.0) {
            // (`--night-colors`) the district's lamp, a fifth of them another (a replaced head, a
            // private or park light; inferred)
            var tint = sky_district_lamp(l.pos.xz);
            if (lu_u01(seed ^ 40503u) < 0.2) {
                tint = sky_lamp_type(lu_u01(seed ^ 1640531535u));
            }
            out.rad = tint * dot(out.rad, vec3<f32>(0.2126, 0.7152, 0.0722));
        } else if (lu_u01(seed ^ 1640531535u) < 0.3) {
            out.rad = vec3<f32>(2.1, 0.78, 0.10) * (dot(out.rad, vec3<f32>(0.2126, 0.7152, 0.0722)) * skyu.lamps.x) + out.rad * (1.0 - skyu.lamps.x);
        }
        let own = exp2(mix(-1.6, 0.6, lu_u01(seed ^ 2545933u))) * select(1.0, 0.25, lu_u01(seed ^ 58349u) < 0.2);
        out.rad = out.rad * mix(1.0, own, skyu.lamps.x);
        let level = dot(out.rad, vec3<f32>(0.2126, 0.7152, 0.0722)) / max(skyu.bloom.x, 1e-20);
        if (level > 1.2) {
            // (`--night-colors` eases it: compressed this hard, the hundreds of lamps of an avenue
            // seen end on added up to a thin line)
            out.rad = out.rad * mix(1.0, 1.2 * pow(level / 1.2, mix(0.2, 0.55, skyu.fog2.z)) / level, skyu.lamps.x);
        }
        let size = mix(1.0, clamp(0.75 + 0.1 * log2(max(level, 1e-3) / 1.2), 0.7, 1.6), skyu.lamps.x);
        out.clip = frame.view_proj * vec4<f32>(l.pos + (right * c.x + up * c.y) * r_m * size, 1.0);
    }
    return out;
}

@fragment
fn far_lamp_fs(in: FlOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) {
        discard;
    }
    let g = exp(-3.0 * r2);
    return vec4<f32>(in.rad * g, 0.0);
}
