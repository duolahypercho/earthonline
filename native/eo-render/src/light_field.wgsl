// The light field's forward feed (`--light-field`, light_field.rs): one compute stage at the
// occlusion target's half resolution, run after `encode_ao` has written the target (and before
// `--rt-contact` folds its near field in), so every lit pass the composite does not reach
// (props, people, leaves, water; the city past the traced fade) takes its indirect light from
// the same world cache the rays fill, the next frame, through `ao_fetch` (surfaces_ao_use.wgsl).
// rt_scene.rs `module_source` prepends `enable wgpu_ray_query;`, `look_common_source()` and
// `rt_scene.wgsl` (group 0: `look`, `rt_sh`); radiance_cache_sample.wgsl comes in at group 2.
//
// Per texel: the world point from the full-resolution depth at the texel's own pixel (the one
// the occlusion pass reads, so the view depth matches `lk_ao_z`), the normal from the depth's
// cross-differences, then the cache's irradiance E there and the open sky's irradiance E_o at
// that normal: what an open hemisphere of the cache's escaping rays integrates to
// (rt_scene.wgsl `rt_sky_radiance`). The cache's share of the open light, v = min(lum E /
// lum E_o, 1), scales the screen's visibility (a = a_s v), and what E holds beyond E_o v (a
// surplus of bounce, its colour) is the bounce (rgb = (E - E_o v)+ a_s / pi). The forward rig's
// open sky x a + its bounce then come to E x a_s: the cache's light at the large scale, the
// screen's occlusion at the small one. Blended in by the cache's confidence.

struct LfFeed {
    // xyz the eye, w spare
    cam: vec4<f32>,
    // x the share of the cache's answer (0: the target untouched), y selects evidence, z local coverage and w posed visibility
    params: vec4<f32>,
    // xy half-resolution size (the occlusion target's), zw the depth's
    size: vec4<u32>,
};

@group(1) @binding(0) var<uniform> lf: LfFeed;
@group(1) @binding(1) var lf_depth: texture_depth_2d;
// the occlusion target as `encode_ao` left it (a copy) and the target itself
@group(1) @binding(2) var lf_ao_in: texture_2d<f32>;
@group(1) @binding(3) var lf_ao_out: texture_storage_2d<rgba16float, write>;

// Only the diagnostic pipeline binds these texels. Zero in w means unwritten.
// lf-proof: @group(1) @binding(4) var lf_proof: texture_storage_2d<rgba32float, write>;
// lf-proof: fn lf_record(hp: vec2i, depth: f32, confidence: f32, weight: f32) {
// lf-proof:     if (lf.params.y == 0.) { return; }
// lf-proof:     let stamp = f32(1u + (rc.update_counts.z & 0xffffffu));
// lf-proof:     textureStore(lf_proof, hp, vec4f(depth, confidence, weight, stamp));
// lf-proof: }

// Camera-relative position of a full-resolution pixel; w the raw depth (0: sky, reverse-Z).
fn lf_pos(px: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(lf.size.zw);
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(lf_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let w = look.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(d, 1e-9), 1.0);
    return vec4<f32>(w.xyz / w.w, d);
}

// The step to a neighbour (sky: none, so the other side is taken).
fn lf_step_to(px: vec2<i32>, p: vec3<f32>) -> vec3<f32> {
    let q = lf_pos(px);
    if (q.w <= 0.0) {
        return vec3<f32>(1e6);
    }
    return q.xyz - p;
}

// The surface normal from the depth, the smaller step on each axis, toward the eye.
fn lf_normal(px: vec2<i32>, p: vec3<f32>) -> vec3<f32> {
    let r = lf_step_to(px + vec2<i32>(1, 0), p);
    let l = -lf_step_to(px - vec2<i32>(1, 0), p);
    let d = lf_step_to(px + vec2<i32>(0, 1), p);
    let u = -lf_step_to(px - vec2<i32>(0, 1), p);
    let dx = select(l, r, dot(r, r) < dot(l, l));
    let dy = select(u, d, dot(d, d) < dot(u, u));
    var n = cross(dy, dx);
    let len2 = dot(n, n);
    if (!(len2 > 1e-20) || dot(dx, dx) > 1e10 || dot(dy, dy) > 1e10) {
        return normalize(-p);
    }
    n = n * inverseSqrt(len2);
    if (dot(n, -p) < 0.0) {
        n = -n;
    }
    // lf:valid-normal
    return n;
}

// The open sky's irradiance at n: the legacy hemisphere split at the horizon (the cosine-weighted
// share above it is (1 + n.y) / 2) and the environment's SH irradiance at the rig's scale.
fn lf_open_irradiance(n: vec3<f32>) -> vec3<f32> {
    let up = 0.5 + 0.5 * n.y;
    let hemi = look.hemi_sky.xyz * up + look.hemi_ground.xyz * (1.0 - up);
    let phys = clamp(look.hemi_sky.w, 0.0, 1.0);
    let env_i = mix(look.ambient.w * look.env_class.x, 1.0, phys);
    return hemi + rt_sh(n) * env_i;
}

// A 10 micrometre ray start is below f32 position precision in this
// scene. A fixed millimetre covers near-field reconstruction error
// without scaling the offset through thin barriers at the map edge.
fn lf_receiver_start()->f32 {
    return 0.001;
}

@compute @workgroup_size(8, 8, 1)
fn lf_feed(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= lf.size.x || gid.y >= lf.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let src = textureLoad(lf_ao_in, hp, 0);
    let px = min(hp * 2, vec2<i32>(lf.size.zw) - 1);
    let c = lf_pos(px);
    if (c.w <= 0.0 || lf.params.x <= 0.0) {
        // lf-proof: lf_record(hp, c.w, 0., 0.);
        textureStore(lf_ao_out, hp, src);
        return;
    }
    let n = lf_normal(px, c.xyz);
    let e = rc_sample_irradiance(c.xyz + lf.cam.xyz, n, normalize(-c.xyz));
    let w = clamp(e.a, 0.0, 1.0) * lf.params.x;
    // lf-proof: lf_record(hp, c.w, e.a, w);
// sf:INTERIOR_VOLUMES_ALL+
    if (TRUE_SOURCES && rt_iv_eval(c.xyz + lf.cam.xyz).seal_sky > 0.5) {
        textureStore(lf_ao_out, hp, lf_inside(c.xyz + lf.cam.xyz, n, e, src.a));
        return;
    }
// sf:end
    if (w <= 0.0) {
        textureStore(lf_ao_out, hp, src);
        return;
    }
    let eo = lf_open_irradiance(n);
    let lo = lk_luma(eo);
    let vis = select(1.0, clamp(lk_luma(e.rgb) / max(lo, 1e-6), 0.0, 1.0), lo > 1e-6);
    let bounce = max(e.rgb - eo * vis, vec3<f32>(0.0)) * (src.a / LK_PI);
    textureStore(lf_ao_out, hp, vec4<f32>(mix(src.rgb, bounce, w), mix(src.a, src.a * vis, w)));
}

// (`--true-sources`) A surface in a room takes the cache's light and nothing from the sky. `e` is
// already the valid probes' own, the finer grid before the coarser. Where no probe is known, one
// short ray along the normal asks the surface it meets; a ray that meets none brings nothing.
// The alpha, the share of open sky, is zero.
fn lf_inside(world: vec3<f32>, n: vec3<f32>, e: vec4<f32>, open: f32) -> vec4<f32> {
    var light = e.rgb;
    if (!(e.a > 0.0)) {
        light = vec3<f32>(0.0);
        let start = world + n * 0.02;
        let h = rt_hit(start, n, 0.0, 4.0);
        if (h.hit) {
            let far = rc_sample_irradiance(start + n * h.t + h.n * 0.02, h.n, -n);
            if (far.a > 0.0) { light = h.albedo * far.rgb; }
        }
    }
    return vec4<f32>(max(light, vec3<f32>(0.0)) * (open / LK_PI), 0.0);
}
