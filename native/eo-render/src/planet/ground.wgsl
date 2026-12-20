// Planet and far-shore entry points share a module. Only the regional
// surface reads this binding. The SF heightfield and its FarU stay unused.
@group(0) @binding(0) var<uniform> frame: Frame;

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

// Map in ECEF metres, independent of the current local east and north.
// U follows the tangent, V runs against the OpenGL map's image-up axis.
// Blend surface gradients so a flat normal texel never changes the DEM.
fn ground_scan(p: vec3f, dx: vec3f, dy: vec3f, n: vec3f, layer: i32) -> GroundScan {
    let inv = cc0_linv(layer);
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
        let projection = transpose(mat2x3f(t * inv.x, -b * inv.y));
        let tap = cc0_tap_raw(projection * p, projection * dx, projection * dy, layer);
        let nz = sqrt(max(1. - dot(tap.n, tap.n), 0.04));
        result.slope += (t * tap.n.x + b * tap.n.y) * (w / nz);
        result.rgb += tap.alb.rgb * w;
        result.rough += tap.rough * w;
        result.ao += tap.ao * w;
    }
    // Use the measured mean to preserve the terrain tint shared by the
    // coarse cut, the surface cards and ray hits. Mix relative reflectance
    // only after each scan has been calibrated against its own mean.
    result.rgb = clamp(result.rgb / max(cc0_lmean(layer).rgb, vec3f(0.001)), vec3f(0.35), vec3f(2.2));
    return result;
}

struct GroundLight {
    n: vec3f,
    rough: f32,
    direct: vec3f,
    indirect: vec3f,
    response: vec3f,
    reflection: vec3f,
    fresnel: vec3f,
}

fn ground_shade(v: GroundV) -> GroundLight {
    let dx = dpdx(v.metres);
    let dy = dpdy(v.metres);
    let n0 = normalize(v.normal);
    let distance_m = length(v.eye_ray);
    // Interpolate the still-sea geometry first. Fade only on the water
    // side of the walking cutoff. Legacy exteriors carry a negative sentinel.
    let wet = 1. - smoothstep(0., GROUND_DRY_M, v.height_m);
    let ready = GROUND_SOIL >= 0 && cc0_on(CC0_RUN_GROUND);
    let amount = 1. - smoothstep(512., 1536., distance_m);
    if (v.height_m < 0. || amount <= 0. || (!ready && wet <= 0.)) {
        let response = v.albedo / FS_PI;
        return GroundLight(n0, 0.9, response * planet_direct(n0), response * planet_indirect(n0),
                           response, vec3f(0.), vec3f(0.));
    }

    var n = n0;
    var albedo = v.albedo;
    var rough = 0.9;
    var ao = 1.;
    if (ready && wet < 1.) {
        let basis = mat3x3f(v.east, v.up, v.south);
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
        albedo = mix(albedo, min(albedo * scan.rgb, vec3f(0.85)), weight);
        rough = mix(rough, clamp(scan.rough, 0.65, 0.95), weight);
        ao = mix(ao, scan.ao, weight);
    }

    // Unresolved ocean waves. Convert Cox-Munk mean square slope to an
    // equivalent microfacet width (alpha = roughness squared). Use the
    // shared water shader's visible-facet Fresnel, never a local bay map.
    let mss = 0.003 + 0.00512 * length(skyu.wind.xy);
    let sea = wet * amount;
    rough = mix(rough, min(sqrt(sqrt(mss)), 1.), sea);
    let view = -v.eye_ray / max(distance_m, 1e-5);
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
    let indirect = planet_indirect(n) * response * ao;

    // A rough surface sees a wider sky lobe. Keep the exact radiance added
    // and its multiplier so the deferred composite can replace it once.
    let r = reflect(-view, n);
    let sky = lk_sky_dome(vec3f(r.x, max(r.y, 0.004), r.z));
    let radiance = mix(sky, fs_sh(n) / FS_PI, rough * rough);
    let weight = vec3f(fresnel * ao);
    let reflection = radiance * weight * (look.ambient.w * look.env_class.w);
    return GroundLight(n, rough, direct, indirect, response * ao, reflection, weight);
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
