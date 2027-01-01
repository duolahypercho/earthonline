// Opt-in multi-bounce real-time path tracer (`--path-trace` / `--realtime-pt`,
// rt_path_trace.rs): hardware ray queries (`EXPERIMENTAL_RAY_QUERY`) over the
// traced city (`rt_scene.wgsl`, group 0), composited in the same frame
// (`rt_composite.wgsl`).
//
// Core stages (always compiled with `--path-trace`):
//  * `pt_trace`:    IGN+R2 blue-noise multi-bounce diffuse path tracer (2
//                   bounces real-time, 4 bounces under `--pt-reference`; NEE
//                   direct sun + local lights + emissive mesh bounce; closed
//                   on terminal bounce by NVIDIA SHaRC `--sharc` when enabled,
//                   otherwise sky-visibility / canyon closure).
//  * `pt_temporal`: motion-vector + plane-distance reprojection with 3x3
//                   variance clamp (24 frames moving, 256 stationary, 1024 in
//                   `--pt-reference`).
//  * `pt_atrous`:   3-pass SVGF edge-aware 5x5 B3-spline filter (bypassed once
//                   stationary converges or under `--pt-reference`).
//
// Optional NVIDIA real-time PT upgrades (compiled out byte-identically when off):
//  * `// sf:SHARC`:       world-space spatial hash radiance cache terminal closure
//                         (`rt_sharc_sample.wgsl` at `@group(3)`).
//  * `// sf:RESTIR_GI`:   Ouyang et al. 2021 spatiotemporal path reservoir reuse
//                         (`pt_gi_res_temporal`, `pt_gi_res_spatial` with exact
//                         Jacobian determinant + visibility validation).
//  * `// sf:PT_SPECULAR`: unified multi-bounce GGX VNDF specular path tracer
//                         (`pt_spec_trace`, NRD ReBLUR-style virtual-motion
//                         `pt_spec_temporal`, contact-hardening `pt_spec_atrous`).
//  * `// sf:PT_REFERENCE`: unbiased 4-bounce stationary Monte Carlo reference
//                         mode (disables firefly clamp, SHaRC shortcut & blur).

struct RtPathTrace {
    // xyz the eye, w the frame index (exact in a float to 2^24)
    cam: vec4<f32>,
    // xyz forward, w ray reach (m)
    fwd: vec4<f32>,
    // previous frame camera (world -> clip), eye (w 1: history usable), forward (w 1: stationary)
    prev_vp: mat4x4<f32>,
    prev_cam: vec4<f32>,
    prev_fwd: vec4<f32>,
    // x origin offset (m), y origin offset per m of view depth, z max bounces, w max frames (moving)
    params: vec4<f32>,
    // x fade start (m), y fade end (m), z firefly luminance clamp, w max frames (stationary)
    limits: vec4<f32>,
    // half-resolution active size (xy), full-resolution active size (zw)
    size: vec4<u32>,
    // previous half-res active size (xy), allocated half-res size (zw)
    prev_size: vec4<u32>,
};

// Frame inputs (group 1): uniform, opaque depth, G-buffer N, B, C, D, optional velocity.
@group(1) @binding(0) var<uniform> pt: RtPathTrace;
@group(1) @binding(1) var pt_depth: texture_depth_2d;
@group(1) @binding(2) var pt_gb_n: texture_2d<f32>;
@group(1) @binding(3) var pt_gb_b: texture_2d<f32>;
@group(1) @binding(4) var pt_gb_c: texture_2d<f32>;
@group(1) @binding(5) var pt_gb_d: texture_2d<f32>;
@group(1) @binding(6) var pt_vel: texture_2d<f32>;

// Stage targets (group 2): trace 4 5 [9]; temporal 0 1 2 3 8, 4 5; a-trous 0 1 2, 4 6 7.
@group(2) @binding(0) var pt_in_a: texture_2d<f32>;
@group(2) @binding(1) var pt_in_b: texture_2d<f32>;
@group(2) @binding(2) var pt_in_c: texture_2d<f32>;
@group(2) @binding(3) var pt_in_d: texture_2d<f32>;
@group(2) @binding(4) var pt_out_a: texture_storage_2d<rgba16float, write>;
@group(2) @binding(5) var pt_out_b: texture_storage_2d<rgba32float, write>;
@group(2) @binding(6) var pt_out_c: texture_storage_2d<r32float, write>;
@group(2) @binding(7) var<uniform> pt_step: vec4<u32>;
@group(2) @binding(8) var pt_in_e: texture_2d<f32>;

// sf:RESTIR_GI+
// 48-byte ReSTIR GI path reservoir (Ouyang et al. 2021).
struct PtGiReservoir {
    // xyz: first-bounce sample hit world pos (or ray dir if sky miss), w: sky_vis (1 = sky miss)
    pos_sky: vec4<f32>,
    // xyz: sample hit normal (or -ray_dir if sky miss), w: M (sample count)
    n_m: vec4<f32>,
    // rgb: total outgoing radiance L_o at sample point, w: unbiased reservoir weight W
    rad_w: vec4<f32>,
};

@group(2) @binding(9) var<storage, read_write> pt_gi_res_out: array<PtGiReservoir>;
@group(2) @binding(10) var<storage, read> pt_gi_res_in_a: array<PtGiReservoir>;
@group(2) @binding(11) var<storage, read> pt_gi_res_in_b: array<PtGiReservoir>;
// sf:end

const PT_NONE: f32 = -1.0;
const PT_LUMA_SIGMA: f32 = 4.0;
const PT_LUMA_FLOOR: f32 = 0.1;

// sf:INTERIOR_PBR+
const RT_PASS_GI: bool = true;
// sf:end

fn pt_pos(px: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(pt.size.zw);
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(pt_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    return vec4<f32>(w.xyz / w.w, d);
}

// Camera-relative point at view depth `vd` along half-res texel `hp`'s ray (`hp * 2`).
fn pt_ray_rel(hp: vec2<i32>, vd: f32) -> vec3<f32> {
    let dims = vec2<f32>(pt.size.zw);
    let uv = (vec2<f32>(hp * 2) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    let w = look.inv_view_proj * ndc;
    let dir = w.xyz / w.w;
    return dir * (vd / max(dot(dir, pt.fwd.xyz), 1e-6));
}

// Composite guide luminance (including sky_vis * SH fill, matching `rt_gi.wgsl`).
fn pt_guide(v: vec4<f32>, n: vec3<f32>) -> f32 {
    return lk_luma(v.rgb) + v.a * lk_luma(rt_sh(n) * (look.ambient.w * look.env_class.x * 0.65));
}

// Spatially blue-noise-like Interleaved Gradient Noise + R2 temporal shift.
fn pt_blue_rand2(p: vec2<u32>, frame: u32) -> vec2<f32> {
    let p_f = vec2<f32>(p);
    let ign0 = fract(52.9829189 * fract(dot(p_f, vec2<f32>(0.06711056, 0.00583715))));
    let ign1 = fract(52.9829189 * fract(dot(p_f + vec2<f32>(17.0, 31.0), vec2<f32>(0.06711056, 0.00583715))));
    let r2 = f32(frame % 4096u) * vec2<f32>(0.7548776662, 0.5698402910);
    return fract(vec2<f32>(ign0, ign1) + r2);
}

// Exact static-city camera reprojection `prev_vp * world` (opaque G-buffer holds static
// city surfaces; moving vehicles/pedestrians live in `CityPart::Rest` and `pt_vel`).
fn pt_reproject_uv(world: vec3<f32>) -> vec3<f32> {
    let clip = pt.prev_vp * vec4<f32>(world, 1.0);
    if (clip.w > 1e-4) {
        return vec3<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5, 1.0);
    }
    return vec3<f32>(-1.0, -1.0, 0.0);
}

// 9-tap dilated dynamic agent motion detector (`pt_vel` populated by `sky.encode_pre_velocity`).
// Returns reactive strength in [0, 1] when a moving vehicle or pedestrian (screen velocity
// differing from static camera motion by > 0.25 px) overlaps or borders `px` (including wake).
fn pt_dyn_reactive(px: vec2<i32>, cam_mv: vec2<f32>) -> f32 {
    let vel_dims = textureDimensions(pt_vel, 0);
    if (vel_dims.x <= 1u || vel_dims.y <= 1u) {
        return 0.0;
    }
    let vmax = vec2<i32>(vel_dims) - 1;
    let dims_f = vec2<f32>(pt.size.zw);
    let offs = array<vec2<i32>, 9>(
        vec2<i32>(0, 0),
        vec2<i32>(-6, 0), vec2<i32>(6, 0), vec2<i32>(0, -6), vec2<i32>(0, 6),
        vec2<i32>(-16, 0), vec2<i32>(16, 0), vec2<i32>(0, -16), vec2<i32>(0, 16),
    );
    var react = 0.0;
    for (var k = 0; k < 9; k++) {
        let vp = clamp(px + offs[k], vec2<i32>(0), vmax);
        let mv = textureLoad(pt_vel, vp, 0).xy;
        if (abs(mv.x) < 100.0 && abs(mv.y) < 100.0) {
            let dyn_px = length((mv - cam_mv) * dims_f);
            if (dyn_px > 0.25) {
                let w = select(0.65, 1.0, k < 5);
                react = max(react, w * smoothstep(0.25, 1.5, dyn_px));
            }
        }
    }
    return react;
}

// ---------------------------------------------------------------------------
// Stage 1: IGN+R2 blue-noise multi-bounce path trace (+ SHaRC & ReSTIR GI seed).
// ---------------------------------------------------------------------------

// Match the reflected-hit key. Shadow strength enables visibility testing,
// it is not the intensity of an unobstructed light. Roof and weather
// transmission are physical attenuation even with the shadow query disabled.
fn pt_key_light(p: vec3f, l: vec3f, reach: f32, nl: f32) -> f32 {
// sf:SOURCE_LIGHTING+
    var vis = rt_solar_transmission();
    if (look.key_dir.w > 0.) {
        vis *= rt_sun_visible(p, l, reach);
    }
    let cosine = nl;
// sf:SOURCE_LIGHTING-
    if (look.key_dir.w <= 0.) { return 0.; }
    var vis = rt_solar_transmission() * rt_sun_visible(p, l, reach);
    let cosine = nl * look.key_dir.w;
// sf:end
// sf:ENCLOSED_LIGHT&INTERIOR_VOLUMES_ALL|SOURCE_LIGHTING&INTERIOR_VOLUMES_ALL+
    vis *= 1. - rt_iv_eval(p).seal_sun;
// sf:end
    return cosine * vis;
}

@compute @workgroup_size(8, 8)
fn pt_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let px = min(hp * 2, vec2<i32>(pt.size.zw) - 1);
    let gn = textureLoad(pt_gb_n, px, 0);
    let c = pt_pos(px);
    let vd = dot(c.xyz, pt.fwd.xyz);
// sf:RESTIR_GI+
    let lin = gid.y * pt.prev_size.z + gid.x;
// sf:end
    if (gn.a < 0.25 || c.w <= 0.0 || vd >= pt.limits.y) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        textureStore(pt_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, PT_NONE));
// sf:RESTIR_GI+
        pt_gi_res_out[lin] = PtGiReservoir(vec4<f32>(0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0));
// sf:end
        return;
    }

    let v = normalize(-c.xyz);
    var n = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let world = c.xyz + pt.cam.xyz;
    let frame = u32(pt.cam.w);
    let u_dir0 = pt_blue_rand2(gid.xy, frame);

    var ray_o = world + n * (pt.params.x + pt.params.y * vd);
    var ray_d = rt_cosine(n, u_dir0);
    let ray_d0 = ray_d;
    var throughput = vec3<f32>(LK_PI);

    let max_bounces = clamp(u32(pt.params.z + 0.5), 1u, select(6u, 8u, TRUE_SOURCES));
    var irr = vec3<f32>(0.0);
    var sky_vis = 0.0;
    let sun_dir = look.key_dir.xyz;
    let shadow_reach = pt.fwd.w * 1.25;

// sf:RESTIR_GI+
    var hit0_pos = ray_d0;
    var hit0_n = -ray_d0;
    var hit0_valid = false;
// sf:end

// sf:SURFACE_LIGHTING+
    var prev_was_metal = false;
    var prev_n = n;
// sf:end
    for (var bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
        let hit = rt_hit(ray_o, ray_d, 0.015, pt.fwd.w);
        if (!hit.hit) {
            if (bounce == 0u) {
                sky_vis = 1.0;
            }
// sf:SURFACE_LIGHTING+
            // First-miss SH is added by the composite using sky_vis. For a
            // secondary escape evaluate the rig at the scattering surface.
            var sky = rt_hemi_radiance(ray_d);
            if (bounce > 0u) {
                sky = select(rt_rig_irradiance(prev_n) / LK_PI, rt_open_radiance(ray_d), prev_was_metal || TRUE_SOURCES);
            }
// sf:SURFACE_LIGHTING-
            var sky = rt_hemi_radiance(ray_d);
// sf:ENCLOSED_LIGHT+
            let escape = rt_escape(ray_o);
            if (!TRUE_SOURCES) { sky_vis *= escape.a; }
            if (!TRUE_SOURCES) { sky = escape.rgb + sky * escape.a; }
// sf:end
            irr = irr + throughput * sky;
// sf:end
            break;
        }

        let hp_w = ray_o + ray_d * hit.t + hit.n * clamp(hit.t * 0.008, 0.004, 0.03);
// sf:RESTIR_GI+
        if (bounce == 0u) {
            hit0_pos = hp_w;
            hit0_n = hit.n;
            hit0_valid = true;
        }
// sf:end

        let nl = dot(hit.n, sun_dir);
// sf:SURFACE_LIGHTING|SHARC|RESTIR_GI|PT_REFERENCE+
        // Each diffuse hit may see a sunlit patch, even in a shaded street.
        if (nl > 0.0) {
// sf:!SURFACE_LIGHTING&!SHARC&!RESTIR_GI&!PT_REFERENCE+
        if (bounce == 0u && nl > 0.0) {
// sf:end
            let key_light = pt_key_light(hp_w, sun_dir, shadow_reach, nl);
            if (key_light > 0.0) {
// sf:SURFACE_LIGHTING+
                irr += throughput * rt_metal_brdf(hit, -ray_d, sun_dir) * look.key.xyz * key_light;
// sf:end
                irr = irr + throughput * (hit.albedo / LK_PI) * look.key.xyz * key_light;
            }
        }
// sf:SOURCE_LIGHTING|SHARC|RESTIR_GI|PT_REFERENCE+
        if (rt_water.lights.x > 0.5) {
            var reflected = vec3f(0.);
            let practical = rt_eval_local_lights(hp_w, hit.n, hit, -ray_d, &reflected);
            irr += throughput * (hit.albedo * practical.rgb / LK_PI + reflected);
        }
        irr += throughput * (rt_emitted(hit) + select(rt_hit_emissive(hit, true), vec3f(0.), TRUE_SOURCES));
// sf:!SURFACE_LIGHTING&!SOURCE_LIGHTING&!SHARC&!RESTIR_GI&!PT_REFERENCE+
        // Rim fill for consistency with the city rig.
        let n_rim = max(dot(hit.n, look.rim_dir.xyz), 0.0);
        if (n_rim > 0.0) {
            irr = irr + throughput * (hit.albedo / LK_PI) * look.rim.xyz * f32(!TRUE_SOURCES) * n_rim;
        }
// sf:RT_REFINE&!SOURCE_LIGHTING&!SHARC&!RESTIR_GI&!PT_REFERENCE+
        if (!TRUE_SOURCES) { irr = irr + throughput * hit.emissive; }
// sf:end

// sf:SHARC&!PT_REFERENCE+
        // NVIDIA SHaRC terminal closure: close infinite diffuse multi-bounce cleanly
        // from the world-space spatial hash radiance cache (zero wall leaking).
        if (bounce + 1u >= max_bounces) {
            let u_sh = rt_rand2(gid.xy, frame, 0x7f4a7c15u + bounce);
            let cached = sharc_query_jittered(hp_w, hit.n, u_sh);
            if (cached.a > 0.05) {
                irr = irr + throughput * (hit.albedo / LK_PI) * cached.rgb;
            } else {
                let sky_dir = rt_cosine(hit.n, rt_rand2(gid.xy, frame, 0x85ebca6bu + bounce * 0xc2b2ae35u));
                let vis = rt_sun_visible(hp_w, sky_dir, pt.fwd.w);
                var sky = select(rt_hemi_radiance(sky_dir), rt_open_radiance(sky_dir), TRUE_SOURCES);
// sf:SHARC&!PT_REFERENCE&ENCLOSED_LIGHT+
                let escape = rt_escape(hp_w);
                if (!TRUE_SOURCES) { sky = escape.rgb + sky * escape.a; }
// sf:SHARC&!PT_REFERENCE+
                irr = irr + throughput * hit.albedo * sky * vis;
            }
            break;
        }
// sf:end

// sf:SURFACE_LIGHTING+
        // A closed recess cannot receive unshadowed sky at the depth limit.
        // Take one cosine-weighted visibility sample in the exit hemisphere.
        // No further surface scattering beyond the configured bounce count.
        prev_n = hit.n;
        // The probability of sampling a grain equals its area fraction.
        // Divide the selected component by that probability only once.
        let select_u = rt_rand2(gid.xy, frame, 0x68bc21ebu + bounce).x;
        let bounce_u = rt_rand2(gid.xy, frame, 0x85ebca6bu + bounce * 0xc2b2ae35u);
        prev_was_metal = select_u < hit.metal;
        var step = RtScatter(rt_cosine(hit.n, bounce_u), hit.albedo / max(1.0 - hit.metal, 1e-6));
        if (prev_was_metal) {
            step = rt_metal_scatter(hit, -ray_d, bounce_u);
        }
        if (dot(step.dir, hit.n) <= 0.) { break; }
        if (bounce + 1u >= max_bounces) {
            let sky_dir = step.dir;
            let vis = rt_sun_visible(hp_w, sky_dir, pt.fwd.w);
            var sky = select(rt_rig_irradiance(hit.n) / LK_PI, rt_open_radiance(sky_dir), prev_was_metal || TRUE_SOURCES);
// sf:SURFACE_LIGHTING&ENCLOSED_LIGHT+
            let escape = rt_escape(hp_w);
            if (!TRUE_SOURCES) { sky = escape.rgb + sky * escape.a; }
// sf:SURFACE_LIGHTING+
            irr += throughput * step.weight * sky * vis;
            break;
        }
// sf:SURFACE_LIGHTING-
        // Terminal bounce or low-albedo hit: close remaining indirect sky/ambient energy.
        let next_energy = lk_luma(throughput * hit.albedo) / LK_PI;
        if (bounce + 1u >= max_bounces || next_energy < 0.35) {
// sf:!SURFACE_LIGHTING&PT_REFERENCE+
            break;
// sf:!SURFACE_LIGHTING&!PT_REFERENCE&SOURCE_LIGHTING|!SURFACE_LIGHTING&!PT_REFERENCE&ENCLOSED_LIGHT|!SURFACE_LIGHTING&!PT_REFERENCE&RESTIR_GI+
            let exit_dir = rt_cosine(hit.n, rt_rand2(gid.xy, frame, 0x85ebca6bu + bounce * 0xc2b2ae35u));
            let visibility = rt_sun_visible(hp_w, exit_dir, pt.fwd.w);
            var sky = select(rt_rig_irradiance(hit.n) / LK_PI, rt_open_radiance(exit_dir), TRUE_SOURCES);
// sf:!SURFACE_LIGHTING&!PT_REFERENCE&ENCLOSED_LIGHT+
            let escape = rt_escape(hp_w);
            if (!TRUE_SOURCES) { sky = escape.rgb + sky * escape.a; }
// sf:!SURFACE_LIGHTING&!PT_REFERENCE&SOURCE_LIGHTING|!SURFACE_LIGHTING&!PT_REFERENCE&ENCLOSED_LIGHT|!SURFACE_LIGHTING&!PT_REFERENCE&RESTIR_GI+
            irr += throughput * hit.albedo * sky * visibility;
// sf:!SURFACE_LIGHTING&!PT_REFERENCE&!SOURCE_LIGHTING&!ENCLOSED_LIGHT&!RESTIR_GI+
            if (!TRUE_SOURCES) { irr = irr + throughput * (hit.albedo / LK_PI) * rt_rig_irradiance(hit.n) * 0.65; }
// sf:SURFACE_LIGHTING-
            break;
        }

// sf:end
        if (bounce >= 1u) {
            let u_rr = rt_rand2(gid.xy, frame, 0x9e3779b9u + bounce * 0x27d4eb2du).x;
            let p_survive = clamp(max(throughput.r, max(throughput.g, throughput.b)) / LK_PI, 0.05, 0.85);
            if (u_rr > p_survive) {
// sf:!SURFACE_LIGHTING&!SOURCE_LIGHTING&!ENCLOSED_LIGHT&!SHARC&!RESTIR_GI&!PT_REFERENCE+
                if (!TRUE_SOURCES) { irr = irr + throughput * (hit.albedo / LK_PI) * rt_rig_irradiance(hit.n) * 0.50; }
// sf:end
                break;
            }
            throughput = throughput / p_survive;
        }

// sf:SURFACE_LIGHTING+
        ray_d = step.dir;
        throughput *= step.weight;
// sf:SURFACE_LIGHTING-
        let u_next = rt_rand2(gid.xy, frame, 0x85ebca6bu + bounce * 0xc2b2ae35u);
        ray_d = rt_cosine(hit.n, u_next);
        throughput = throughput * hit.albedo;
// sf:end
        if (lk_luma(throughput) < 0.06 && !TRUE_SOURCES) {
            break;
        }
        ray_o = hp_w;
    }

// sf:!PT_REFERENCE+
    let cap = pt.limits.z / max(look.key.w, 0.15);
    let lum = lk_luma(irr);
    if (lum > cap) {
        irr = irr * (cap / max(lum, 1e-5));
    }
// sf:end

// sf:RESTIR_GI+
    // Store initial ReSTIR GI path sample (`L_o = irr / PI`, initial W = PI / max(dot(n, d0), 1e-4)).
    let cos0 = max(dot(n, ray_d0), 1e-4);
    let l_out0 = irr / LK_PI;
    let init_w = LK_PI / cos0;
    pt_gi_res_out[lin] = PtGiReservoir(
        vec4<f32>(select(ray_d0, hit0_pos, hit0_valid), sky_vis),
        vec4<f32>(hit0_n, 1.0),
        vec4<f32>(l_out0, init_w),
    );
// sf:end

    textureStore(pt_out_a, hp, vec4<f32>(irr, sky_vis));
    textureStore(pt_out_b, hp, vec4<f32>(n, vd));
}

// sf:RESTIR_GI+
// ---------------------------------------------------------------------------
// ReSTIR GI (Ouyang et al. 2021): Temporal + Jacobian-Corrected Spatial Reuse.
// ---------------------------------------------------------------------------

fn pt_gi_target_pdf(world: vec3<f32>, n: vec3<f32>, r: PtGiReservoir) -> f32 {
    if (r.n_m.w <= 0.0 || r.rad_w.w <= 0.0) {
        return 0.0;
    }
    let dir = select(normalize(r.pos_sky.xyz - world), normalize(r.pos_sky.xyz), r.pos_sky.w > 0.5);
    let cos_t = max(dot(n, dir), 0.0);
    if (cos_t <= 1e-4) {
        return 0.0;
    }
    let lum = lk_luma(r.rad_w.rgb);
    // Keep sky-miss samples alive with a small guide floor so open sky visibility is never dropped.
    return max(lum, select(0.0, 0.05, r.pos_sky.w > 0.5)) * cos_t;
}

// Exact ReSTIR GI solid-angle Jacobian determinant J(r -> q) (Ouyang et al. Eq. 11).
fn pt_gi_jacobian(world_q: vec3<f32>, world_r: vec3<f32>, r: PtGiReservoir) -> f32 {
    if (r.pos_sky.w > 0.5) {
        // Sample is an infinite sky direction: solid angle mapping is identity.
        return 1.0;
    }
    let x_s = r.pos_sky.xyz;
    let n_s = r.n_m.xyz;
    let v_r = world_r - x_s;
    let v_q = world_q - x_s;
    let d2_r = dot(v_r, v_r);
    let d2_q = dot(v_q, v_q);
    if (d2_r < 0.0625 || d2_q < 0.0625) {
        return 0.0;
    }
    let cos_r = dot(n_s, v_r * inverseSqrt(d2_r));
    let cos_q = dot(n_s, v_q * inverseSqrt(d2_q));
    if (cos_r < 0.08 || cos_q < 0.08) {
        return 0.0;
    }
    return clamp((cos_q / cos_r) * (d2_r / d2_q), 0.1, 10.0);
}

@compute @workgroup_size(8, 8)
fn pt_gi_res_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let lin = gid.y * pt.prev_size.z + gid.x;
    let cur = pt_gi_res_in_a[lin];
    let g = textureLoad(pt_in_b, hp, 0);

    if (g.w < 0.0 || pt.prev_cam.w <= 0.5) {
        pt_gi_res_out[lin] = cur;
        return;
    }

    let px = min(hp * 2, vec2<i32>(pt.size.zw) - 1);
    let c = pt_pos(px);
    let world = c.xyz + pt.cam.xyz;
    let reproj = pt_reproject_uv(world);
    if (reproj.z < 0.5 || any(reproj.xy < vec2<f32>(0.0)) || any(reproj.xy >= vec2<f32>(1.0))) {
        pt_gi_res_out[lin] = cur;
        return;
    }

    let cur_uv = (vec2<f32>(px) + 0.5) / vec2<f32>(pt.size.zw);
    let react = pt_dyn_reactive(px, cur_uv - reproj.xy);

    let prev_dims = vec2<i32>(pt.prev_size.xy);
    let q = clamp(vec2<i32>(floor(reproj.xy * vec2<f32>(prev_dims))), vec2<i32>(0), prev_dims - 1);
    let pg = textureLoad(pt_in_c, q, 0);
    let expect = dot(world - pt.prev_cam.xyz, pt.prev_fwd.xyz);
    let z_tol = 0.03 * expect + 0.10;
    if (pg.w < 0.0 || abs(pg.w - expect) > z_tol || dot(pg.xyz, g.xyz) < 0.85) {
        pt_gi_res_out[lin] = cur;
        return;
    }

    let prev_lin = u32(q.y) * pt.prev_size.z + u32(q.x);
    var prev = pt_gi_res_in_b[prev_lin];
    if (prev.n_m.w <= 0.0 || prev.rad_w.w <= 0.0) {
        pt_gi_res_out[lin] = cur;
        return;
    }

    var max_m = select(16.0, 48.0, pt.prev_fwd.w > 0.5);
    if (react > 0.01) {
        max_m = min(max_m, mix(8.0, 3.0, react));
    }
    prev.n_m.w = min(prev.n_m.w, max_m);

    let p_cur = pt_gi_target_pdf(world, g.xyz, cur);
    let p_prev = pt_gi_target_pdf(world, g.xyz, prev);
    let w_cur = p_cur * cur.rad_w.w * cur.n_m.w;
    let w_prev = p_prev * prev.rad_w.w * prev.n_m.w;
    let w_sum = w_cur + w_prev;
    let m_tot = cur.n_m.w + prev.n_m.w;
    let u = rt_rand2(gid.xy, u32(pt.cam.w), 0x4f1bbcdcu).x;

    var out = cur;
    out.n_m.w = m_tot;
    if (w_sum <= 1e-8) {
        out.rad_w.w = 0.0;
    } else if (u * w_sum < w_prev && p_prev > 1e-7) {
        out = prev;
        out.n_m.w = m_tot;
        out.rad_w.w = min(w_sum / max(m_tot * p_prev, 1e-7), 400.0);
    } else if (p_cur > 1e-7) {
        out.rad_w.w = min(w_sum / max(m_tot * p_cur, 1e-7), 400.0);
    } else {
        out.rad_w.w = 0.0;
    }
    pt_gi_res_out[lin] = out;
}

@compute @workgroup_size(8, 8)
fn pt_gi_res_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let lin = gid.y * pt.prev_size.z + gid.x;
    let g0 = textureLoad(pt_in_b, hp, 0);
    if (g0.w < 0.0) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        return;
    }

    let dims = vec2<i32>(pt.size.xy);
    let px0 = min(hp * 2, vec2<i32>(pt.size.zw) - 1);
    let c0 = pt_pos(px0);
    let world0 = c0.xyz + pt.cam.xyz;
    let n0 = g0.xyz;
    let p0 = pt_ray_rel(hp, g0.w);
    let plane_tol = 0.14 + 0.015 * g0.w;
    let frame = u32(pt.cam.w);

    let center = pt_gi_res_in_a[lin];
    let p_c = pt_gi_target_pdf(world0, n0, center);
    var w_sum = p_c * center.rad_w.w * center.n_m.w;
    var m_sum = center.n_m.w;
    var win = center;
    var win_pdf = p_c;
    var reused_from_neighbor = false;

    let radius = 16.0;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let u2 = rt_rand2(gid.xy, frame, 0x2545f491u + k * 0x9e3779b9u);
        let ang = 6.28318530718 * u2.x;
        let rad = radius * sqrt(u2.y);
        let q = hp + vec2<i32>(round(vec2<f32>(cos(ang), sin(ang)) * rad));
        if (any(q < vec2<i32>(0)) || any(q >= dims) || all(q == hp)) {
            continue;
        }
        let gq = textureLoad(pt_in_b, q, 0);
        if (gq.w < 0.0 || dot(n0, gq.xyz) < 0.85) {
            continue;
        }
        let pq = pt_ray_rel(q, gq.w);
        if (abs(dot(pq - p0, n0)) > plane_tol) {
            continue;
        }
        let qlin = u32(q.y) * pt.prev_size.z + u32(q.x);
        let rq = pt_gi_res_in_a[qlin];
        if (rq.n_m.w <= 0.0 || rq.rad_w.w <= 0.0) {
            continue;
        }
        let qpx = min(q * 2, vec2<i32>(pt.size.zw) - 1);
        let world_q = pt_pos(qpx).xyz + pt.cam.xyz;
        let jac = pt_gi_jacobian(world0, world_q, rq);
        if (jac <= 0.0) {
            continue;
        }
        let p_q = pt_gi_target_pdf(world0, n0, rq);
        if (p_q <= 1e-7) {
            continue;
        }
        let rq_m = min(rq.n_m.w, 16.0);
        let wi = (p_q / jac) * rq.rad_w.w * rq_m;
        w_sum += wi;
        m_sum += rq_m;
        let u_sel = rt_rand2(gid.xy, frame, 0x85ebca6bu + k * 0x517cc1b7u).x;
        if (u_sel * w_sum <= wi) {
            win = rq;
            win_pdf = p_q;
            reused_from_neighbor = true;
        }
    }

    var out_irr = vec3<f32>(0.0);
    var out_sky = 0.0;
    if (win_pdf > 1e-7 && m_sum > 0.0 && w_sum > 0.0) {
        let final_w = min(w_sum / max(m_sum * win_pdf, 1e-7), 400.0);
        let ray_o = world0 + n0 * (pt.params.x + pt.params.y * g0.w);
        var vis = 1.0;
        var cos_t = 0.0;
        if (win.pos_sky.w > 0.5) {
            let dir = normalize(win.pos_sky.xyz);
            cos_t = max(dot(n0, dir), 0.0);
            if (reused_from_neighbor && cos_t > 1e-4) {
                vis = rt_sun_visible(ray_o, dir, pt.fwd.w);
            }
            out_sky = vis * clamp(cos_t * final_w / LK_PI, 0.0, 1.0);
        } else {
            let dv = win.pos_sky.xyz - ray_o;
            let dist = length(dv);
            if (dist > 0.05) {
                let dir = dv / dist;
                cos_t = max(dot(n0, dir), 0.0);
                if (reused_from_neighbor && cos_t > 1e-4) {
                    vis = rt_local_vis(ray_o, dir, max(dist - 0.08, 0.04));
                }
            }
        }
        out_irr = win.rad_w.rgb * (cos_t * final_w * vis);
        let cap = pt.limits.z / max(look.key.w, 0.15);
        let lum = lk_luma(out_irr);
        if (lum > cap) {
            out_irr *= cap / max(lum, 1e-5);
        }
    }
    textureStore(pt_out_a, hp, vec4<f32>(out_irr, out_sky));
}
// sf:end

// ---------------------------------------------------------------------------
// Stage 2: SVGF temporal accumulation (plane-distance + motion-vector reproj).
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn pt_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let cur = textureLoad(pt_in_a, hp, 0);
    let g = textureLoad(pt_in_b, hp, 0);
    if (g.w < 0.0) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        textureStore(pt_out_b, hp, vec4<f32>(0.0));
        return;
    }

    let dims = vec2<i32>(pt.size.xy);
    let prev_dims = vec2<i32>(pt.prev_size.xy);
    let px = min(hp * 2, vec2<i32>(pt.size.zw) - 1);
    let stationary = pt.prev_fwd.w > 0.5 && pt.prev_cam.w > 0.5 && all(dims == prev_dims);
    var hist = vec4<f32>(0.0);
    var mom = vec4<f32>(0.0);
    var hist_valid = false;
    var cam_mv = vec2<f32>(0.0);

    if (stationary) {
        let pg = textureLoad(pt_in_c, hp, 0);
        if (pg.w >= 0.0 && abs(pg.w - g.w) < 0.02 * g.w + 0.05 && dot(pg.xyz, g.xyz) > 0.95) {
            hist = textureLoad(pt_in_d, hp, 0);
            mom = textureLoad(pt_in_e, hp, 0);
            hist_valid = true;
        }
    } else if (pt.prev_cam.w > 0.5) {
        let c = pt_pos(px);
        let world = c.xyz + pt.cam.xyz;
        let reproj = pt_reproject_uv(world);
        if (reproj.z > 0.5) {
            let cur_uv = (vec2<f32>(px) + 0.5) / vec2<f32>(pt.size.zw);
            cam_mv = cur_uv - reproj.xy;
            let f = reproj.xy * vec2<f32>(prev_dims) - 0.25;
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(world - pt.prev_cam.xyz, pt.prev_fwd.xyz);
            let z_tol = 0.03 * expect + 0.10;
            var wsum = 0.0;
            for (var k = 0; k < 4; k++) {
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
                if (any(q < vec2<i32>(0)) || any(q >= prev_dims)) {
                    continue;
                }
                let pg = textureLoad(pt_in_c, q, 0);
                if (pg.w < 0.0 || abs(pg.w - expect) > z_tol || dot(pg.xyz, g.xyz) < 0.85) {
                    continue;
                }
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                hist = hist + textureLoad(pt_in_d, q, 0) * bw;
                mom = mom + textureLoad(pt_in_e, q, 0) * bw;
                wsum = wsum + bw;
            }
            if (wsum > 0.05) {
                hist = hist / wsum;
                mom = mom / wsum;
                hist_valid = true;
            } else {
                hist = vec4<f32>(0.0);
                mom = vec4<f32>(0.0);
            }
        }
    }

// sf:PT_REFERENCE+
    let react = 0.0;
// sf:PT_REFERENCE-
    let react = pt_dyn_reactive(px, cam_mv);
// sf:end
    if (hist_valid && (!stationary || react > 0.01)) {
        let p0 = pt_ray_rel(hp, g.w);
        let plane_tol = 0.12 + 0.015 * g.w;
        var m1 = vec4<f32>(0.0);
        var m2 = vec4<f32>(0.0);
        var cnt = 0.0;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let nq = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
                let ng = textureLoad(pt_in_b, nq, 0);
                if (ng.w >= 0.0 && dot(ng.xyz, g.xyz) > 0.75) {
                    let pq = pt_ray_rel(nq, ng.w);
                    if (abs(dot(pq - p0, g.xyz)) <= plane_tol) {
                        let s = textureLoad(pt_in_a, nq, 0);
                        m1 = m1 + s;
                        m2 = m2 + s * s;
                        cnt = cnt + 1.0;
                    }
                }
            }
        }
        if (cnt >= 3.0) {
            let mean = m1 / cnt;
            let sigma = max(sqrt(max(m2 / cnt - mean * mean, vec4<f32>(0.0))), mean * 0.08);
            let k_clip = mix(3.2, 1.35, react);
            hist = clamp(hist, max(mean - sigma * k_clip, vec4<f32>(0.0)), mean + sigma * k_clip);
        }
    }

    var max_n = select(pt.params.w, pt.limits.w, stationary);
    if (react > 0.01) {
        max_n = min(max_n, mix(8.0, 3.0, react));
    }
    let n = min(mom.x + 1.0, max_n);
    let alpha = 1.0 / n;
    let gs = pt_guide(cur, g.xyz);
    textureStore(pt_out_a, hp, mix(hist, cur, alpha));
    textureStore(pt_out_b, hp, vec4<f32>(n, mix(mom.yz, vec2<f32>(gs, gs * gs), alpha), select(0.0, 1.0, stationary)));
}

// ---------------------------------------------------------------------------
// Stage 3: SVGF edge-aware a-trous filter (exact plane distance + 3x3 variance).
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn pt_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let last = pt_step.y == 1u;
    let g0 = textureLoad(pt_in_b, hp, 0);
    let c0 = textureLoad(pt_in_a, hp, 0);
    if (g0.w < 0.0) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        if (last) {
            textureStore(pt_out_c, hp, vec4<f32>(PT_NONE));
        }
        return;
    }
    let step = i32(pt_step.x);
    let mom0 = textureLoad(pt_in_c, hp, 0);
// sf:PT_REFERENCE+
    let bypass = true;
// sf:PT_REFERENCE-
    let bypass = step == 0 || (mom0.w > 0.5 && mom0.x >= 32.0);
// sf:end
    if (bypass) {
        textureStore(pt_out_a, hp, c0);
        if (last) {
            textureStore(pt_out_c, hp, vec4<f32>(g0.w));
        }
        return;
    }

    let dims = vec2<i32>(pt.size.xy);
    let p0 = pt_ray_rel(hp, g0.w);
    let kern = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    let tol = 0.08 * (1.0 + 0.02 * g0.w) * f32(step);

    // 3x3 filtered variance + young-history boost (matching `rt_gi.wgsl`).
    var var3 = 0.0;
    var n0 = 0.0;
    for (var k = 0; k < 9; k++) {
        let q = clamp(hp + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), dims - 1);
        let m = textureLoad(pt_in_c, q, 0);
        var3 = var3 + max(m.z - m.y * m.y, 0.0);
        if (k == 4) {
            n0 = m.x;
        }
    }
    let i0 = pt_guide(c0, g0.xyz);
    let sd = sqrt(var3 / 9.0) / (1.0 + f32(pt_step.z));
    let young = 1.0 - lk_smooth(1.0, 6.0, n0);
    let lstop = PT_LUMA_SIGMA * sd + (PT_LUMA_FLOOR + young) * max(i0, 1e-3);

    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q = hp + vec2<i32>(dx, dy) * step;
            if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                continue;
            }
            let gq = textureLoad(pt_in_b, q, 0);
            if (gq.w < 0.0) {
                continue;
            }
            let nd = dot(g0.xyz, gq.xyz);
            if (nd < 0.7) {
                continue;
            }
            let wn = pow(nd, 32.0);
            let pq = pt_ray_rel(q, gq.w);
            let dist = abs(dot(pq - p0, g0.xyz));
            let wp = exp(-dist / tol);
            let cq = textureLoad(pt_in_a, q, 0);
            let wl = exp(-abs(pt_guide(cq, gq.xyz) - i0) / lstop);
            let w = kern[dx + 2] * kern[dy + 2] * wn * wp * wl;
            sum = sum + cq * w;
            wsum = wsum + w;
        }
    }

    let r = select(c0, sum / wsum, wsum > 1e-6);
    textureStore(pt_out_a, hp, r);
    if (last) {
        textureStore(pt_out_c, hp, vec4<f32>(g0.w));
    }
}

// sf:PT_SPECULAR+
// ---------------------------------------------------------------------------
// Unified Multi-Bounce GGX Specular Path Tracer + NVIDIA ReBLUR-Style Denoiser
// (`--pt-specular` / `--realtime-pt`).
// ---------------------------------------------------------------------------

// Heitz 2018 GGX Visible Normal Distribution Function (VNDF) importance sampler.
fn pt_ggx_vndf(n: vec3<f32>, v: vec3<f32>, rough: f32, u: vec2<f32>) -> vec3<f32> {
    if (rough < 0.04) {
        return reflect(-v, n);
    }
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t1 = normalize(cross(up, n));
    let t2 = cross(n, t1);
    let v_loc = vec3<f32>(dot(v, t1), dot(v, t2), max(dot(v, n), 1e-4));

    let a = max(rough * rough, 0.002);
    let vh = normalize(vec3<f32>(a * v_loc.x, a * v_loc.y, v_loc.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let b1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 1e-7);
    let b2 = cross(vh, b1);

    let r = sqrt(clamp(u.x, 0.0, 0.9999));
    let phi = 6.28318530718 * u.y;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;

    let nh = p1 * b1 + p2 * b2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    let h_loc = normalize(vec3<f32>(a * nh.x, a * nh.y, max(0.0, nh.z)));
    let h_w = normalize(t1 * h_loc.x + t2 * h_loc.y + n * h_loc.z);
    return reflect(-v, h_w);
}

// sf:PT_SPECULAR&PT_REFERENCE+
// The composite already applies the integrated material response. Sample
// incoming light conditional on a direction above the surface. Replacing
// rejected samples with perfect reflections puts a spike in every rough lobe.
fn pt_reference_direction(n: vec3f, v: vec3f, rough: f32, u: vec2f) -> vec3f {
    var xi = u;
    for (var i = 0u; i < 16u; i++) {
        let direction = pt_ggx_vndf(n, v, rough, xi);
        if (dot(direction, n) > 0.) { return direction; }
        xi = rt_rand2(bitcast<vec2u>(u), 0u, i);
    }
    // Bound the rejection loop with a diffuse direction, never a mirror.
    return rt_cosine(n, xi);
}

// As on the terminal diffuse bounce, a covered hit cannot import the
// outdoor rig. Reuse the sample available on a cache miss at either hit.
fn pt_reference_environment(hit: RtHit, p: vec3f, reach: f32, xi: vec2f) -> vec3f {
    if (TRUE_SOURCES) { return vec3f(0.); }
    let direction = rt_cosine(hit.n, xi);
    let visibility = rt_sun_visible(p, direction, reach);
    var sky = rt_rig_irradiance(hit.n) / LK_PI;
// sf:PT_SPECULAR&PT_REFERENCE&ENCLOSED_LIGHT+
    let escape = rt_escape(p);
    sky = escape.rgb + sky * escape.a;
// sf:PT_SPECULAR&PT_REFERENCE+
    return hit.albedo * sky * visibility;
}

// sf:PT_SPECULAR+
fn pt_spec_shade_hit(hit: RtHit, hp_w: vec3<f32>, v_dir: vec3<f32>, shadow_reach: f32, u_sh: vec2<f32>) -> vec3<f32> {
    var rad = rt_emitted(hit) + select(rt_hit_emissive(hit, false), vec3f(0.), TRUE_SOURCES);
    let sun_dir = look.key_dir.xyz;
    let nl = dot(hit.n, sun_dir);
    if (nl > 0.0) {
        let kl = pt_key_light(hp_w, sun_dir, shadow_reach, nl);
        if (kl > 0.0) {
            rad += (hit.albedo / LK_PI) * look.key.xyz * kl;
// sf:PT_SPECULAR&SURFACE_LIGHTING+
            if (hit.metal > 0.05) {
                rad += rt_metal_brdf(hit, v_dir, sun_dir) * look.key.xyz * kl;
            }
// sf:PT_SPECULAR+
        }
    }
    if (rt_water.lights.x > 0.5) {
        var reflected = vec3<f32>(0.0);
        let practical = rt_eval_local_lights(hp_w, hit.n, hit, v_dir, &reflected);
        rad += hit.albedo * practical.rgb / LK_PI + reflected;
    }
// sf:PT_SPECULAR&SHARC+
    let cached = sharc_query_jittered(hp_w, hit.n, u_sh);
    if (cached.a > 0.05) {
        rad += (hit.albedo / LK_PI) * cached.rgb;
    } else {
// sf:PT_SPECULAR&PT_REFERENCE+
        rad += pt_reference_environment(hit, hp_w, shadow_reach, u_sh);
// sf:PT_SPECULAR&SHARC&!PT_REFERENCE+
        rad += (hit.albedo / LK_PI) * rt_rig_irradiance(hit.n) * f32(!TRUE_SOURCES) * 0.60;
// sf:PT_SPECULAR&SHARC+
    }
// sf:PT_SPECULAR&!SHARC&!PT_REFERENCE+
    rad += (hit.albedo / LK_PI) * rt_rig_irradiance(hit.n) * f32(!TRUE_SOURCES) * 0.65;
// sf:PT_SPECULAR+
    return rad;
}

@compute @workgroup_size(8, 8)
fn pt_spec_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let px = min(hp * 2, vec2<i32>(pt.size.zw) - 1);
    let gn = textureLoad(pt_gb_n, px, 0);
    let c = pt_pos(px);
    let vd = dot(c.xyz, pt.fwd.xyz);
    if (gn.a < 0.25 || c.w <= 0.0 || vd >= pt.limits.y) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        textureStore(pt_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, PT_NONE));
        return;
    }

    let gc = textureLoad(pt_gb_c, px, 0);
    let gd = textureLoad(pt_gb_d, px, 0);
    let rough0 = clamp(abs(gc.a), 0.02, 1.0);
// sf:PT_SPECULAR&!PT_REFERENCE+
    // Matte surfaces (`rough > 0.65`) hand off smoothly to filtered hemisphere / SHaRC in
    // `rt_composite.wgsl`, avoiding wide-lobe 1-spp specular noise on rough sidewalks & stucco.
    if (rough0 > 0.65 && gn.a < 0.85) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        textureStore(pt_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, PT_NONE));
        return;
    }
// sf:PT_SPECULAR+
    let v0 = normalize(-c.xyz);
    var n0 = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n0, v0) < 0.0) {
        n0 = -n0;
    }
    let world0 = c.xyz + pt.cam.xyz;
    let frame = u32(pt.cam.w);
    let u0 = pt_blue_rand2(gid.xy + vec2<u32>(53u, 97u), frame);
// sf:PT_SPECULAR&PT_REFERENCE+
    let ray_d = pt_reference_direction(n0, v0, rough0, u0);
// sf:PT_SPECULAR&!PT_REFERENCE+
    var ray_d = pt_ggx_vndf(n0, v0, rough0, u0);
    if (dot(ray_d, n0) <= 1e-4) {
        ray_d = reflect(-v0, n0);
    }
// sf:PT_SPECULAR+

    let reach = max(pt.fwd.w * 2.4, 340.0);
    let shadow_reach = pt.fwd.w * 1.4;
    var ray_o = world0 + n0 * (pt.params.x + pt.params.y * vd);
    var spec_rad = vec3<f32>(0.0);
    var hit_dist = reach;
    let env_scale = max(gd.a * 4.0, 0.0);
    let night_w = 1.0 - smoothstep(-0.04, 0.08, look.sun.y);

    let hit1 = rt_hit(ray_o, ray_d, 0.015, reach);
    if (!hit1.hit) {
        spec_rad = rt_sample_sky_clouds(ray_d, max(env_scale, 0.01), night_w);
    } else {
        hit_dist = hit1.t;
        let hp1 = ray_o + ray_d * hit1.t + hit1.n * clamp(hit1.t * 0.008, 0.004, 0.03);
        let u_sh1 = rt_rand2(gid.xy, frame, 0x94d049bbu);
        let flag_glossy = (hit1.flags & (RT_F_GLASS | RT_HF_CAR_PAINT | RT_HF_WATER)) != 0u;
        var is_glossy = flag_glossy;
        var hit1_metal = 0.0;
        var hit1_rough = select(0.55, 0.08, flag_glossy);
// sf:PT_SPECULAR&SURFACE_LIGHTING+
        hit1_metal = hit1.metal;
        hit1_rough = hit1.rough;
        is_glossy = is_glossy || hit1.metal > 0.35 || hit1.rough < 0.30;
// sf:PT_SPECULAR+

        if (is_glossy) {
            // True 2nd specular bounce for mirrors, building glass, chrome, water, and wet cars.
            let v1 = -ray_d;
            let nv1 = max(dot(hit1.n, v1), 1e-4);
            let f0_1 = select(vec3<f32>(0.04), clamp(hit1.albedo, vec3<f32>(0.04), vec3<f32>(1.0)), hit1_metal > 0.5);
            let f1 = f0_1 + (1.0 - f0_1) * pow(1.0 - nv1, 5.0);
            let base1 = pt_spec_shade_hit(hit1, hp1, v1, shadow_reach, u_sh1);
            let r2_eff = max(hit1_rough, rough0 * 0.75);
            let u2 = rt_rand2(gid.xy, frame, 0x27d4eb2du);
// sf:PT_SPECULAR&PT_REFERENCE+
            let d2 = pt_reference_direction(hit1.n, v1, r2_eff, u2);
// sf:PT_SPECULAR&!PT_REFERENCE+
            var d2 = pt_ggx_vndf(hit1.n, v1, r2_eff, u2);
            if (dot(d2, hit1.n) <= 1e-4) {
                d2 = reflect(-v1, hit1.n);
            }
// sf:PT_SPECULAR+
            let hit2 = rt_hit(hp1, d2, 0.015, reach * 0.75);
            var bounce2 = vec3<f32>(0.0);
            if (!hit2.hit) {
                bounce2 = rt_sample_sky_clouds(d2, max(env_scale, 0.01), night_w);
            } else {
                let hp2 = hp1 + d2 * hit2.t + hit2.n * clamp(hit2.t * 0.008, 0.004, 0.03);
                bounce2 = pt_spec_shade_hit(hit2, hp2, -d2, shadow_reach, rt_rand2(gid.xy, frame, 0x517cc1b7u));
            }
            spec_rad = base1 * (1.0 - f1) + bounce2 * f1;
        } else {
            spec_rad = pt_spec_shade_hit(hit1, hp1, -ray_d, shadow_reach, u_sh1);
        }
    }

// sf:PT_SPECULAR&!PT_REFERENCE+
    let cap = mix(10.0, 3.5, smoothstep(0.08, 0.55, rough0)) / max(look.key.w, 0.18);
    let lum = lk_luma(spec_rad);
    if (lum > cap) {
        spec_rad *= cap / max(lum, 1e-5);
    }
// sf:PT_SPECULAR+

    textureStore(pt_out_a, hp, vec4<f32>(spec_rad, hit_dist));
    textureStore(pt_out_b, hp, vec4<f32>(n0, vd));
}

fn pt_spec_history_limit(rough: f32, full: f32, stationary: bool, react: f32) -> f32 {
    let moving_cap = mix(4.0, 24.0, smoothstep(0.04, 0.45, rough));
// sf:PT_SPECULAR&PT_REFERENCE+
    // The stationary reference averages mirror samples as long as diffuse.
    let stat_cap = full;
// sf:PT_SPECULAR&!PT_REFERENCE+
    let stat_cap = select(mix(8.0, full, smoothstep(0.03, 0.25, rough)), full, rough > 0.04);
// sf:PT_SPECULAR+
    var max_n = select(moving_cap, stat_cap, stationary);
    if (react > 0.01) {
        max_n = min(max_n, mix(8.0, 3.0, react));
    }
    return max_n;
}

// ReBLUR-style virtual-motion + surface-motion temporal accumulation for specular PT.
@compute @workgroup_size(8, 8)
fn pt_spec_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let cur = textureLoad(pt_in_a, hp, 0);
    let g = textureLoad(pt_in_b, hp, 0);
    if (g.w < 0.0) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        textureStore(pt_out_b, hp, vec4<f32>(0.0));
        return;
    }

    let dims = vec2<i32>(pt.size.xy);
    let prev_dims = vec2<i32>(pt.prev_size.xy);
    let px = min(hp * 2, vec2<i32>(pt.size.zw) - 1);
    let rough = clamp(abs(textureLoad(pt_gb_c, px, 0).a), 0.02, 1.0);
    let stationary = pt.prev_fwd.w > 0.5 && pt.prev_cam.w > 0.5 && all(dims == prev_dims);

    var hist = vec4<f32>(0.0);
    var mom = vec4<f32>(0.0);
    var hist_valid = false;
    var cam_mv = vec2<f32>(0.0);
    var react = 0.0;

    // Upward bumpy/wet roads have animated rain-ripple normal maps; tolerate ripple jitter so
    // drizzle never flushes temporal history to `n = 1` every frame.
    let nd_stat = select(0.94, 0.76, g.y > 0.75);
    let nd_move = select(0.86, 0.70, g.y > 0.75);

    if (stationary) {
// sf:PT_SPECULAR&!PT_REFERENCE+
        react = pt_dyn_reactive(px, vec2<f32>(0.0));
// sf:PT_SPECULAR+
        let pg = textureLoad(pt_in_c, hp, 0);
        if (pg.w >= 0.0 && abs(pg.w - g.w) < 0.02 * g.w + 0.05 && dot(pg.xyz, g.xyz) > nd_stat) {
            hist = textureLoad(pt_in_d, hp, 0);
            mom = textureLoad(pt_in_e, hp, 0);
            hist_valid = true;
        }
    } else if (pt.prev_cam.w > 0.5) {
        let c = pt_pos(px);
        let world = c.xyz + pt.cam.xyz;
        let surf_reproj = pt_reproject_uv(world);
        if (surf_reproj.z > 0.5) {
            let cur_uv = (vec2<f32>(px) + 0.5) / vec2<f32>(pt.size.zw);
            cam_mv = cur_uv - surf_reproj.xy;
        }
// sf:PT_SPECULAR&!PT_REFERENCE+
        react = pt_dyn_reactive(px, cam_mv);
// sf:PT_SPECULAR+
        // Virtual reflected point parallax reprojection (NRD ReBLUR): mirrors the reflected
        // hit along the view ray so smooth planar reflections track without smearing.
        let view_dir = normalize(c.xyz);
        let virt_world = world + view_dir * min(cur.a, 240.0);
        let virt_clip = pt.prev_vp * vec4<f32>(virt_world, 1.0);
        var uv = surf_reproj.xy;
        var valid_uv = surf_reproj.z > 0.5;
        if (virt_clip.w > 1e-4 && rough < 0.35 && react <= 0.5) {
            let virt_uv = vec2<f32>(virt_clip.x / virt_clip.w * 0.5 + 0.5, 0.5 - virt_clip.y / virt_clip.w * 0.5);
            let virt_w = 1.0 - smoothstep(0.06, 0.32, rough);
            if (valid_uv && all(virt_uv >= vec2<f32>(0.0)) && all(virt_uv < vec2<f32>(1.0))) {
                // Validate that the virtual pixel lies on a compatible specular plane.
                let vq = clamp(vec2<i32>(floor(virt_uv * vec2<f32>(prev_dims))), vec2<i32>(0), prev_dims - 1);
                let vpg = textureLoad(pt_in_c, vq, 0);
                if (vpg.w >= 0.0 && dot(vpg.xyz, g.xyz) > 0.92) {
                    uv = mix(uv, virt_uv, virt_w);
                }
            }
        }
        if (valid_uv && all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0))) {
            let f = uv * vec2<f32>(prev_dims) - 0.25;
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(world - pt.prev_cam.xyz, pt.prev_fwd.xyz);
            let z_tol = 0.04 * expect + 0.14;
            var wsum = 0.0;
            for (var k = 0; k < 4; k++) {
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
                if (any(q < vec2<i32>(0)) || any(q >= prev_dims)) {
                    continue;
                }
                let pg = textureLoad(pt_in_c, q, 0);
                if (pg.w < 0.0 || abs(pg.w - expect) > z_tol || dot(pg.xyz, g.xyz) < nd_move) {
                    continue;
                }
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                hist += textureLoad(pt_in_d, q, 0) * bw;
                mom += textureLoad(pt_in_e, q, 0) * bw;
                wsum += bw;
            }
            if (wsum > 0.05) {
                hist /= wsum;
                mom /= wsum;
                hist_valid = true;
            } else {
                hist = vec4<f32>(0.0);
                mom = vec4<f32>(0.0);
            }
        }
    }

    if (hist_valid && (!stationary || react > 0.01)) {
        // 3x3 neighborhood variance clamp scaled by roughness and dynamic agent reactivity.
        var m1 = vec3<f32>(0.0);
        var m2 = vec3<f32>(0.0);
        var cnt = 0.0;
        let p0 = pt_ray_rel(hp, g.w);
        let plane_tol = 0.12 + 0.015 * g.w;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let nq = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
                let ng = textureLoad(pt_in_b, nq, 0);
                if (ng.w >= 0.0 && dot(ng.xyz, g.xyz) > 0.80) {
                    let pq = pt_ray_rel(nq, ng.w);
                    if (abs(dot(pq - p0, g.xyz)) <= plane_tol) {
                        let s = textureLoad(pt_in_a, nq, 0).rgb;
                        m1 += s;
                        m2 += s * s;
                        cnt += 1.0;
                    }
                }
            }
        }
        if (cnt >= 3.0) {
            let mean = m1 / cnt;
            let sigma = max(sqrt(max(m2 / cnt - mean * mean, vec3<f32>(0.0))), mean * 0.10);
            let k_base = mix(1.5, 3.0, smoothstep(0.05, 0.45, rough));
            let k_clip = mix(k_base, 1.25, react);
            hist = vec4<f32>(clamp(hist.rgb, max(mean - sigma * k_clip, vec3<f32>(0.0)), mean + sigma * k_clip), hist.a);
        }
    }

    let n = min(mom.x + 1.0, pt_spec_history_limit(rough, pt.limits.w, stationary, react));
    let alpha = 1.0 / n;
    var cur_rgb = cur.rgb;
// sf:PT_SPECULAR&!PT_REFERENCE+
    // ReBLUR single-sample firefly soft-clamp once temporal baseline is established.
    if (mom.x >= 4.0 && rough > 0.08 && react <= 0.01) {
        let l_c = lk_luma(cur_rgb);
        let spike_lim = max(mom.y * 5.0, 0.45);
        if (l_c > spike_lim) {
            cur_rgb *= spike_lim / max(l_c, 1e-5);
        }
    }
// sf:PT_SPECULAR+
    let l_cur = lk_luma(cur_rgb);
    textureStore(pt_out_a, hp, vec4<f32>(mix(hist.rgb, cur_rgb, alpha), mix(hist.a, cur.a, max(alpha, 0.25))));
    textureStore(pt_out_b, hp, vec4<f32>(n, mix(mom.yz, vec2<f32>(l_cur, l_cur * l_cur), alpha), select(0.0, 1.0, stationary)));
}

// ReBLUR-style hit-distance & roughness-scaled edge-stopping specular denoiser.
@compute @workgroup_size(8, 8)
fn pt_spec_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let last = pt_step.y == 1u;
    let g0 = textureLoad(pt_in_b, hp, 0);
    let c0 = textureLoad(pt_in_a, hp, 0);
    if (g0.w < 0.0) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        if (last) {
            textureStore(pt_out_c, hp, vec4<f32>(PT_NONE));
        }
        return;
    }

    let px0 = min(hp * 2, vec2<i32>(pt.size.zw) - 1);
    let rough0 = clamp(abs(textureLoad(pt_gb_c, px0, 0).a), 0.02, 1.0);
    let step = i32(pt_step.x);
    let hit_dist = max(c0.a, 0.0);
    // Contact-hardening: crisp reflections where reflected object touches the surface (`hit_dist -> 0`).
    let contact = clamp(hit_dist / max(hit_dist + g0.w * 0.35, 0.20), 0.05, 1.0);
    let blur_strength = smoothstep(0.03, 0.14, rough0) * smoothstep(0.04, 0.20, contact);
    let mom0 = textureLoad(pt_in_c, hp, 0);
// sf:PT_SPECULAR&PT_REFERENCE+
    let bypass = true;
// sf:PT_SPECULAR&!PT_REFERENCE+
    let bypass = step == 0 || blur_strength < 0.02;
// sf:PT_SPECULAR+
    if (bypass) {
        textureStore(pt_out_a, hp, c0);
        if (last) {
            textureStore(pt_out_c, hp, vec4<f32>(g0.w));
        }
        return;
    }

    let dims = vec2<i32>(pt.size.xy);
    let p0 = pt_ray_rel(hp, g0.w);
    let tol = 0.08 * (1.0 + 0.02 * g0.w) * f32(step);
    let l0 = lk_luma(c0.rgb);
    let sd = sqrt(max(mom0.z - mom0.y * mom0.y, 0.0)) / (1.0 + f32(pt_step.z));
    let lstop = 4.0 * sd + 0.35 * max(max(l0, mom0.y), 0.06);
    let nd_min = select(0.78, 0.52, g0.y > 0.75);
    let n_pow = select(32.0, 5.0, g0.y > 0.75);
    let r_tol = select(0.08, 0.16, g0.y > 0.75);
    let kern = array<f32, 3>(0.25, 0.5, 0.25);

    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = hp + vec2<i32>(dx, dy) * step;
            if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                continue;
            }
            let gq = textureLoad(pt_in_b, q, 0);
            if (gq.w < 0.0) {
                continue;
            }
            let nd = dot(g0.xyz, gq.xyz);
            if (nd < nd_min) {
                continue;
            }
            let qpx = min(q * 2, vec2<i32>(pt.size.zw) - 1);
            let rq = clamp(abs(textureLoad(pt_gb_c, qpx, 0).a), 0.02, 1.0);
            let wr = exp(-abs(rq - rough0) / r_tol);
            let pq = pt_ray_rel(q, gq.w);
            let wp = exp(-abs(dot(pq - p0, g0.xyz)) / tol);
            let wn = pow(nd, n_pow);
            let cq = textureLoad(pt_in_a, q, 0);
            let wl = exp(-abs(lk_luma(cq.rgb) - l0) / lstop);
            let w = kern[dx + 1] * kern[dy + 1] * wn * wp * wr * wl;
            sum += cq.rgb * w;
            wsum += w;
        }
    }

    let filtered = select(c0.rgb, sum / wsum, wsum > 1e-6);
    textureStore(pt_out_a, hp, vec4<f32>(mix(c0.rgb, filtered, blur_strength), c0.a));
    if (last) {
        textureStore(pt_out_c, hp, vec4<f32>(g0.w));
    }
}
// sf:end
