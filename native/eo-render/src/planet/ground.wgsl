// Planet and far-shore entry points share a module. Only the regional
// surface reads this binding. The SF heightfield and its FarU stay unused.
@group(0) @binding(0) var<uniform> frame: Frame;
// Existing look bindings for the sky-view table and current cloud dome.
@group(1) @binding(5) var ground_samp: sampler;
@group(1) @binding(20) var ground_atmo: texture_2d<f32>;
@group(1) @binding(23) var ground_cloud: texture_2d<f32>;

struct GroundV {
    @builtin(position) clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) albedo: vec3f,
    @location(2) eye_ray: vec3f,
    @location(3) metres: vec3f,
    @location(4) @interpolate(flat) east: vec3f,
    @location(5) @interpolate(flat) up: vec3f,
    @location(6) @interpolate(flat) south: vec3f,
    @location(7) height_m: f32,
}

@vertex fn ground_vs(@location(0) p: vec3f, @location(1) n: vec3f,
        @location(2) albedo: vec3f, @location(3) height_m: f32,
        @location(4) east: vec4f, @location(5) up: vec4f, @location(6) south: vec4f) -> GroundV {
    let ray = p - look.cam_pos.xyz;
    let basis = mat3x3f(east.xyz, up.xyz, south.xyz);
    let metres = basis * p + vec3f(east.w, up.w, south.w);
    return GroundV(look.view_proj_rel * vec4f(ray, 1.), n, albedo, ray,
        metres, east.xyz, up.xyz, south.xyz, height_m);
}

struct GroundScan {
    rgb: vec3f,
    slope: vec3f,
    rough: f32,
    ao: f32,
}

fn ground_mix(a: GroundScan, b: GroundScan, amount: f32) -> GroundScan {
    return GroundScan(mix(a.rgb, b.rgb, amount), mix(a.slope, b.slope, amount),
                      mix(a.rough, b.rough, amount), mix(a.ao, b.ao, amount));
}

// The CPU chart rebases by whole 15 m periods on each ECEF axis.
// Stagger eight rows of eight centres per period. Wrap only the integer
// seed, never a derivative or the displacement from a centre.
const GROUND_PERIOD_M = 15.;
fn ground_patch(p: vec2f, dx: vec2f, dy: vec2f, layer: i32, axis: u32) -> GroundScan {
    let spacing = GROUND_PERIOD_M / 8.;
    let grid = vec2f(p.x - 0.5 * p.y, p.y) / spacing;
    let f = fract(grid);
    let upper = f.x + f.y > 1.;
    let step_dir = select(1., -1., upper);
    let base = floor(grid) + select(0., 1., upper);
    let q = select(f, 1. - f, upper);
    // A centre has zero weight before the edge opposite it. Adjacent
    // triangles thus agree exactly and often need just one or two scans.
    let bary = vec3f(1. - q.x - q.y, q);
    let blend = smoothstep(vec3f(0.19), vec3f(0.72), bary);
    let weights = blend / dot(blend, vec3f(1.));
    let inv = cc0_linv(layer) * vec2f(1., -1.);
    let misc = cc0_lmisc(layer);
    let mean = GroundScan(cc0_lmean(layer).rgb, vec3f(0.), misc.x, misc.y);
    // Once a pixel covers a patch, its random choice is itself unresolved.
    let footprint = max(length(dx), length(dy)) / spacing;
    let detail = 1. - smoothstep(0.25, 0.8, footprint);
    if (detail <= 0.) { return mean; }

    var result: GroundScan;
    for (var j = 0u; j < 3u; j++) {
        let w = weights[j];
        if (w == 0.) { continue; }
        let corner = vec2f(select(0., 1., j == 1u), select(0., 1., j == 2u));
        let cell = vec2i(base + corner * step_dir);
        let id = vec2f(f32((2 * cell.x + cell.y) & 15), f32(cell.y & 7) + 8. * f32(axis));
        let offset = vec2f(fs_hash(id + 1.7), fs_hash(id + 26.3));
        let angle = 2. * FS_PI * fs_hash(id + 13.2);
        let dir = vec2f(cos(angle), sin(angle));
        let rot = mat2x2f(dir, vec2f(-dir.y, dir.x));
        let d = (q - corner) * (step_dir * spacing);
        let uv = (rot * vec2f(d.x + 0.5 * d.y, d.y)) * inv + offset;
        let gx = (rot * dx) * inv;
        let gy = (rot * dy) * inv;
        var weight = w * detail;
        if (misc.w < 0.) {
            // An unpromoted stream tail shares a slice with other materials.
            // Use this scan's mean where the filter would reach another cell.
            let edge = 0.5 - abs(fract(uv) - 0.5);
            let radius = max(1e-5, max(length(gx), length(gy)) * cc0_grad_scale());
            weight *= smoothstep(radius, 2. * radius, min(edge.x, edge.y));
        }
        // Table rows stay logical. Only the two-layer startup view is rebased.
        let physical_layer = select(layer, layer - GROUND_SOIL, (cc0_run() & ~GROUND_MEASURED) == CC0_RUN_GROUND);
        let tap = ground_tap(uv, gx, gy, physical_layer);
        let nz = sqrt(max(1. - dot(tap.n, tap.n), 0.04));
        // The +Y OpenGL map is already image-up. Undo the chart rotation
        // on its slopes, with the V flip applied only to the texture lookup.
        result.slope += vec3f(transpose(rot) * tap.n, 0.) * (weight / nz);
        result.rgb += mean.rgb * w + (tap.alb.rgb - mean.rgb) * weight;
        result.rough += mean.rough * w + (tap.rough - mean.rough) * weight;
        result.ao += mean.ao * w + (tap.ao - mean.ao) * weight;
    }
    return result;
}

// Preserve the existing filtered contrast bounds while restoring each layer's
// own linear mean before mixing the two mineral finishes.
fn ground_land_texture(rgb: vec3f, mean: vec3f, measured: bool) -> vec3f {
    let rel = clamp(rgb / max(mean, vec3f(0.001)), vec3f(0.35), vec3f(2.2));
    return select(rel, rel * mean, measured);
}

fn ground_land_albedo(base: vec3f, rgb: vec3f, weight: f32, measured: bool) -> vec3f {
    return mix(base, min(select(base * rgb, rgb, measured), vec3f(0.85)), weight);
}

// Map in ECEF metres, independent of the current local east and north.
// Blend surface gradients so a flat normal texel never changes the DEM.
fn ground_scan(p: vec3f, dx: vec3f, dy: vec3f, n: vec3f, layer: i32) -> GroundScan {
    let w2 = n * n;
    let w4 = w2 * w2;
    let weights = w4 / dot(w4, vec3f(1.));
    let axes = mat3x3f(vec3f(1., 0., 0.), vec3f(0., 1., 0.), vec3f(0., 0., 1.));
    var result: GroundScan;
    for (var i = 0u; i < 3u; i++) {
        let w = weights[i];
        if (w < 0.0001) { continue; }
        let t = axes[(i + 1u) % 3u];
        let b = axes[(i + 2u) % 3u] * sign(n[i]);
        let plane = mat2x3f(t, b);
        let project = transpose(plane);
        let material = ground_patch(project * p, project * dx, project * dy, layer, i);
        result.slope += (plane * material.slope.xy) * w;
        result.rgb += material.rgb * w;
        result.rough += material.rough * w;
        result.ao += material.ao * w;
    }
    // The original mode keeps the coarse terrain tint. Calibrate each
    // source independently before blending the two slope ranges.
    result.rgb = ground_land_texture(result.rgb, cc0_lmean(layer).rgb,
        (cc0_run() & GROUND_MEASURED) != 0u);
    return result;
}

fn ground_sea_sky(r: vec3f, rough: f32, env: f32, phys: f32) -> vec3f {
    let clouds = sky_vol_clouds_on(skyu.cirrus) && sky_on(skyu.flags.x, SKY_CLOUDS);
    let weather = vec4f(skyu.atmo3.x, max(skyu.cloud0.z, skyu.prev_eye.w), skyu.atmo2.xy);
    let gain = vec4f(skyu.atmo4.rgb, phys);
    return rr_sea_sky(r, rough, env, gain, weather, clouds,
                      ground_atmo, ground_cloud, ground_samp);
}

// As in look_light, measured daylight is already in physical radiance
// units. Fade to the coarse gain as the detailed surface disappears.
fn ground_gain(coarse: f32, rig: f32, wet: f32, phys: f32, amount: f32) -> f32 {
    let detail = mix(mix(coarse, rig, wet), 1., phys);
    return mix(coarse, detail, amount);
}

// East and south reverse across a pole. Fade their directional influence
// over the last two detail radii, keeping the full wind-speed budget and
// the ECEF cross sea inside one radius of the singularity.
fn ground_spreading(chart_up: vec3f, speed: f32) -> f32 {
    let pole_m = 6371000. * length(chart_up.xy);
    return smoothstep(1536., 3072., pole_m) * smoothstep(0., 1.5, speed);
}

// Wind sea without the city's bathymetry or FFT textures. Each ECEF wave
// makes an integer number of cycles along a chart period. Spread the
// directions over the sphere so the tangent projection works at both poles.
// The result is the normal perturbation in ECEF and remaining slope variance.
fn ground_waves(p: vec3f, dx: vec3f, dy: vec3f, up: vec3f, view: vec3f,
                wind: vec3f, chart_up: vec3f, amount: f32) -> vec4f {
    let modes = array<vec3f, 24>(
        vec3f(  1,   2,   -1), vec3f( -3,   -1,    2), vec3f(  2,   -3,   1), vec3f( -1,    3,   4),
        vec3f(  4,  -2,   -5), vec3f( -5,    5,   -2), vec3f(  3,    7,   5), vec3f(  7,   -4,   6),
        vec3f( -9, -10,    7), vec3f( 11,   12,    3), vec3f(  7,   -5, -17), vec3f(-14,    7, -13),
        vec3f( 13,  21,  -19), vec3f(-28,   -9,   17), vec3f( 36,  -15,  11), vec3f( -8,  -39, -24),
        vec3f( 19, -29,   47), vec3f(-34,   56,   13), vec3f( 54,   23, -49), vec3f(-51,  -58, -44),
        vec3f(-73,   9,  -93), vec3f( 45, -123,  -40), vec3f(106,   79,  91), vec3f(-91, -126, 110),
    );
    let speed = length(wind);
    let spreading = ground_spreading(chart_up, speed);
    let direction = wind / max(speed, 0.01);
    let hours = skyu.wet.w / 3600.;
    let chart = fract(p / GROUND_PERIOD_M);
    var slope = vec3f(0.);
    var total = 0.;
    var resolved = 0.;
    for (var i = 0u; i < 24u; i++) {
        let k = modes[i];
        let freq = length(k) / GROUND_PERIOD_M;
        let dir = normalize(k);
        // Cross seas in a calm, cosine spreading with a sustained wind.
        // A reversing mode goes through zero before it changes direction.
        let spread = mix(1., dot(dir, direction), spreading);
        let axis = (dir - up * dot(dir, up)) * spread;
        let energy = dot(axis, axis);
        total += energy;
        // Filter each direction separately, including at grazing incidence.
        let cycles = max(abs(dot(k, dx)), abs(dot(k, dy))) / GROUND_PERIOD_M;
        let visible = amount * (1. - smoothstep(0.12, 0.48, cycles));
        if (visible <= 0.) { continue; }
        // Deep-water dispersion. Round to whole cycles per animation hour
        // so a wrapped sky clock and a changed local chart preserve phase.
        let turns = round(3600. * sqrt(9.81 * freq / (2. * FS_PI)));
        let phase = dot(k, chart) + f32(i) * 0.618034 - sign(spread) * fract(hours * turns);
        slope += axis * (visible * cos(2. * FS_PI * fract(phase)));
        resolved += energy * visible * visible;
    }
    // As in water.wgsl, preserve the Cox-Munk wind budget as detail fades.
    // Reserve a quarter for short capillaries. A cosine's mean square is 1/2.
    let mss = 0.003 + 0.00512 * speed;
    let scale = 0.75 * mss / max(total, 1e-5);
    // At grazing incidence a steep facet can send the mirror ray through
    // the still sea or even flip the two-sided RT receiver. For up + f*s
    // the reflected ray reaches the tangent plane at
    // 1/f = q + sqrt(q*q + dot(s,s)), q = -dot(s,view) / dot(up,view).
    // Stay inside that bound smoothly and return hidden variance to GGX.
    let s = slope * sqrt(2. * scale);
    let q = max(0., -dot(s, view)) / max(dot(up, view), 1e-4);
    let limit = q + sqrt(q * q + dot(s, s));
    let keep = inverseSqrt(1. + limit * limit);
    return vec4f(s * keep, max(mss - scale * resolved * keep * keep, 0.25 * mss));
}

struct GroundLight {
    n: vec3f,
    rough: f32,
    direct: vec3f,
    indirect: vec3f,
    response: vec3f,
    reflection: vec3f,
    fresnel: vec3f,
    env: f32,
    sea: bool,
}

fn ground_shade(v: GroundV) -> GroundLight {
    let dx = dpdx(v.metres);
    let dy = dpdy(v.metres);
    let n0 = normalize(v.normal);
    let distance_m = length(v.eye_ray);
    // Interpolate the still-sea geometry first. Fade only on the water
    // side of the walking cutoff. Legacy exteriors carry a negative sentinel.
    let wet = 1. - smoothstep(0., GROUND_DRY_M, v.height_m);
    let coarse_env = look.ambient.w * look.env_class.w;
    let early = textureNumLayers(cc0_albedo) == 2u && (cc0_run() & ~GROUND_MEASURED) == CC0_RUN_GROUND;
    let ready = GROUND_SOIL >= 0 && (early || cc0_on(CC0_RUN_GROUND));
    let amount = 1. - smoothstep(512., 1536., distance_m);
    if (v.height_m < 0. || amount <= 0. || (!ready && wet <= 0.)) {
        let response = v.albedo / FS_PI;
        return GroundLight(n0, 0.9, response * planet_direct(n0), response * planet_indirect(n0),
                           response, vec3f(0.), vec3f(0.), coarse_env, false);
    }

    var n = n0;
    var albedo = v.albedo;
    var rough = 0.9;
    var ao = 1.;
    let basis = mat3x3f(v.east, v.up, v.south);
    if (ready && wet < 1.) {
        let geom = normalize(basis * n0);
        // A granular mineral finish for steeper relief, with no inferred
        // land use or vegetation class. Natural soil and gravel are dielectrics.
        let mineral = 1. - smoothstep(0.72, 0.94, n0.y);
        var scan: GroundScan;
        if (mineral < 1.) {
            scan = ground_scan(v.metres, dx, dy, geom, GROUND_SOIL);
        }
        if (mineral > 0.) {
            let gravel = ground_scan(v.metres, dx, dy, geom, GROUND_GRAVEL);
            scan = ground_mix(scan, gravel, mineral);
        }
        let weight = amount * (1. - wet);
        let slope = transpose(basis) * scan.slope;
        n = normalize(n0 + (slope - n0 * dot(slope, n0)) * weight);
        albedo = ground_land_albedo(albedo, scan.rgb, weight, (cc0_run() & GROUND_MEASURED) != 0u);
        rough = mix(rough, clamp(scan.rough, 0.65, 0.95), weight);
        ao = mix(ao, scan.ao, weight);
        // SURVEYED_PATH_FINISH
    }

    // Only shade the waves. The vertex positions, shoreline and collision
    // keep the same still-sea datum. Filtered slope feeds both GGX and the
    // shared water shader's visible-facet Fresnel.
    let view = -v.eye_ray / max(distance_m, 1e-5);
    let sea = wet * amount;
    var mss = 0.;
    if (sea > 0.) {
        let wind = v.east * skyu.wind.x + v.south * skyu.wind.y;
        let waves = ground_waves(v.metres, dx, dy, normalize(basis * n), basis * view, wind, v.up, sea);
        n = normalize(n + transpose(basis) * waves.xyz);
        mss = waves.w;
        rough = mix(rough, min(sqrt(sqrt(mss)), 1.), sea);
    }
    let nv = clamp(dot(n, view), 0.001, 1.);
    let f0 = mix(0.04, WO_F0, sea);
    let soil_f = mix(0.04, max(1. - rough, 0.04), pow(1. - nv, 5.));
    let sea_f = wo_mean_fresnel(nv, sqrt(0.5 * mss));
    let fresnel = mix(soil_f, sea_f, sea) * amount;
    let response = albedo * ((1. - fresnel) / FS_PI);

    let light = look.key_dir.xyz;
    let half_sum = view + light;
    let h = half_sum / max(length(half_sum), 1e-5);
    let nl = clamp(dot(n, light), 0., 1.);
    let nh = clamp(dot(n, h), 0., 1.);
    let spec = brdf_f_schlick(dot(view, h), vec3f(f0)) * brdf_d_ggx(nh, rough)
             * brdf_v_smith_ggx(nv, nl, rough) * lk_ms_comp(vec3f(f0), nv, rough);
    let direct = planet_direct(n) * (response + amount * spec);
    // Use the full rig on water and the terrain class on dry soil.
    let phys = select(0., clamp(look.hemi_sky.w, 0., 1.), SF_PHYS_SKY);
    let env = ground_gain(coarse_env, look.ambient.w, wet, phys, amount);
    let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
    let sh = fs_sh(n);
    let indirect = (hemi + look.ambient.xyz + sh * env) * response * ao;

    // Replace the exact raster contribution in the deferred composite.
    // The sea samples the same sky as a trace miss, without a second lift.
    let r = reflect(-view, n);
    var radiance = vec3f(0.);
    if (sea < 1.) {
        let sky = lk_sky_dome(vec3f(r.x, max(r.y, 0.004), r.z));
        radiance = mix(sky, sh / FS_PI, rough * rough) * env;
    }
    if (sea > 0.) {
        let water = ground_sea_sky(r, rough, env, phys);
        radiance = mix(radiance, water, sea);
    }
    let weight = vec3f(fresnel * ao);
    return GroundLight(n, rough, direct, indirect, response * ao, radiance * weight, weight, env, sea > 0.);
}

fn ground_color(s: GroundLight) -> vec4f {
    return vec4f(max(vec3f(0.), s.direct + s.indirect + s.reflection), 1.);
}

@fragment fn ground_fs(v: GroundV) -> @location(0) vec4f {
    return ground_color(ground_shade(v));
}

@fragment fn ground_fs_ids(v: GroundV) -> PlanetIds {
    return PlanetIds(ground_color(ground_shade(v)), vec2u(0xffffffffu));
}
