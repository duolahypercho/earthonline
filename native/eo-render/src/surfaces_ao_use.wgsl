// the city shader's side of the occlusion + bounce pass
// (surfaces_ao.wgsl): the previous frame's half-resolution result,
// reprojected with the camera it was made with and refused where the depth it
// recorded is not this surface (disocclusion), so a new view starts open.

@group(1) @binding(3) var lk_ao: texture_2d<f32>;
@group(1) @binding(4) var lk_ao_z: texture_2d<f32>;
@group(1) @binding(5) var lk_ao_samp: sampler;

// sf:LF_PHASE_CORRECT+
// AO, screen-space GI and the forward field all produce sample h at
// full pixel 2*h, centred at 2*h+0.5. Reprojection is in the previous
// full camera's normalized coordinates. Return normalized *active* AO UV
// so the existing DRS path can still map it into its physical allocation.
// The AO target's own producer stamp is authoritative even when the
// current camera no longer uses DRS. Legacy DRS lanes may be zero or
// clamped to the new output size during a transition. The allocation is
// only a bound, never a reason to sample an inactive rectangle.
fn lf_phase_extent(full_size: vec2f, alloc: vec2u) -> vec2i {
    if (!all(full_size >= vec2f(1.)) || !all(full_size == floor(full_size))
        || !all(full_size <= 2. * vec2f(alloc) + vec2f(1.))) {
        return vec2i(0);
    }
    let half_size = vec2i(max(floor(full_size * 0.5), vec2f(1.)));
    if (any(half_size > vec2i(alloc))) { return vec2i(0); }
    return half_size;
}

fn lf_phase_uv(uv: vec2f, full_size: vec2f, half_size: vec2f) -> vec2f {
    let expected_half = max(floor(full_size * 0.5), vec2f(1.));
    if (!all(full_size >= vec2f(1.)) || !all(full_size == floor(full_size)) || !all(expected_half == half_size)) {
        return uv;
    }
    return clamp((uv * full_size * 0.5 + vec2f(0.25)) / half_size, vec2f(0.), vec2f(1.));
}
// sf:end

/// rgb: the bounce (cosine-weighted fraction x radiance of what hides it),
/// a: sky visibility. (0, 0, 0, 1) where nothing usable was recorded.
// How far the surface being shaded has travelled since last frame (a car's own way; agents_draw sets
// it). Last frame's occlusion is read where the surface was, not where this point of the world was.
var<private> ao_travel: vec3<f32>;

fn ao_fetch(at: vec3<f32>) -> vec4<f32> {
    let world = at - ao_travel;
    let none = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (look.ao_params.x < 0.5) {
        return none;
    }
    let clip = look.ao_vp * vec4<f32>(world, 1.0);
    if (clip.w <= 1e-4) {
        return none;
    }
// sf:LF_PHASE_CORRECT-
    let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
// sf:LF_PHASE_CORRECT+
    var uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
// sf:end
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return none;
    }
// sf:!DRS&!LF_PHASE_CORRECT+
    let dims = vec2<i32>(textureDimensions(lk_ao_z));
// sf:DRS&!LF_PHASE_CORRECT+
    let alloc_d = textureDimensions(lk_ao_z);
    let dims = drs_ao_dims(alloc_d);
// sf:end
// sf:LF_PHASE_CORRECT+
    let alloc_d = textureDimensions(lk_ao_z);
    let producer_full = vec2f(look.ao_cam.w, look.ao_fwd.w);
    let dims = lf_phase_extent(producer_full, alloc_d);
    if (any(dims <= vec2i(0))) { return none; }
// sf:end
// sf:!DRS&LF_PHASE_CORRECT+
    // Without DRS the AO producer writes its entire allocation.
    if (any(dims != vec2i(alloc_d))) { return none; }
// sf:end
// sf:LF_PHASE_CORRECT+
    uv = lf_phase_uv(uv, producer_full, vec2f(dims));
// sf:end
// sf:DRS+
    let active_f = vec2<f32>(dims);
    let alloc_f = max(vec2<f32>(alloc_d), vec2<f32>(1.0));
    let uv_c = min(drs_clamp_uv(uv, active_f, alloc_f), max(active_f - vec2<f32>(0.501), vec2<f32>(0.0)) / alloc_f);
// sf:end
// sf:GI_VISIBILITY&!DRS+
    let expect = dot(world - look.ao_cam.xyz, look.ao_fwd.xyz);
    let res = gi_visible_bilinear(uv, expect, 0.04 * expect + 0.12, lk_ao, lk_ao_z, lk_ao_samp);
    if (res.a < 0.) { return none; }
// sf:GI_VISIBILITY&DRS+
    let expect = dot(world - look.ao_cam.xyz, look.ao_fwd.xyz);
    let res = gi_visible_bilinear(uv_c, expect, 0.04 * expect + 0.12, lk_ao, lk_ao_z, lk_ao_samp);
    if (res.a < 0.) { return none; }
// sf:!GI_VISIBILITY&!DRS+
    let tp = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
    let z = textureLoad(lk_ao_z, tp, 0).r;
    let expect = dot(world - look.ao_cam.xyz, look.ao_fwd.xyz);
    if (z < 0.0 || abs(z - expect) > 0.04 * expect + 0.12) {
        return none;
    }
    let res = textureSampleLevel(lk_ao, lk_ao_samp, uv, 0.0);
// sf:!GI_VISIBILITY&DRS+
    let tp = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
    let z = textureLoad(lk_ao_z, tp, 0).r;
    let expect = dot(world - look.ao_cam.xyz, look.ao_fwd.xyz);
    if (z < 0.0 || abs(z - expect) > 0.04 * expect + 0.12) {
        return none;
    }
    let res = textureSampleLevel(lk_ao, lk_ao_samp, drs_clamp_uv(uv, active_f, alloc_f), 0.0);
// sf:end
    if (SF_REF_LOOKDEV && look.lx[17].w > 0.05) {
        // (`--ref-lookdev`) Depth-aware 5-tap cross-bilateral smoothing on real screen-space color
        // bounce (`rgb`) inside covered garages while keeping contact occlusion (`a`) razor-sharp.
        let step_uv = vec2<f32>(1.5) / max(vec2<f32>(dims), vec2<f32>(1.0));
        let z_tol = 0.04 * expect + 0.14;
        var b_sum = res.rgb * 2.0;
        var b_w = 2.0;
        let offs = array<vec2<f32>, 4>(
            vec2<f32>(step_uv.x, 0.0),
            vec2<f32>(-step_uv.x, 0.0),
            vec2<f32>(0.0, step_uv.y),
            vec2<f32>(0.0, -step_uv.y),
        );
        for (var i = 0; i < 4; i = i + 1) {
            let uv_k = clamp(uv + offs[i], vec2<f32>(0.0), vec2<f32>(1.0));
// sf:GI_VISIBILITY&!DRS+
            let tap = gi_visible_bilinear(uv_k, expect, z_tol, lk_ao, lk_ao_z, lk_ao_samp);
            if (tap.a >= 0.) {
                b_sum += tap.rgb;
                b_w += 1.;
            }
// sf:GI_VISIBILITY&DRS+
            let uv_kc = min(drs_clamp_uv(uv_k, active_f, alloc_f), max(active_f - vec2<f32>(0.501), vec2<f32>(0.0)) / alloc_f);
            let tap = gi_visible_bilinear(uv_kc, expect, z_tol, lk_ao, lk_ao_z, lk_ao_samp);
            if (tap.a >= 0.) {
                b_sum += tap.rgb;
                b_w += 1.;
            }
// sf:!GI_VISIBILITY&!DRS+
            let tp_k = clamp(vec2<i32>(uv_k * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
            let zk = textureLoad(lk_ao_z, tp_k, 0).r;
            if (zk > 0.0 && abs(zk - expect) <= z_tol) {
                b_sum = b_sum + textureSampleLevel(lk_ao, lk_ao_samp, uv_k, 0.0).rgb;
                b_w = b_w + 1.0;
            }
// sf:!GI_VISIBILITY&DRS+
            let tp_k = clamp(vec2<i32>(uv_k * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
            let zk = textureLoad(lk_ao_z, tp_k, 0).r;
            if (zk > 0.0 && abs(zk - expect) <= z_tol) {
                b_sum = b_sum + textureSampleLevel(lk_ao, lk_ao_samp, drs_clamp_uv(uv_k, active_f, alloc_f), 0.0).rgb;
                b_w = b_w + 1.0;
            }
// sf:end
        }
        return vec4<f32>(b_sum / b_w, res.a);
    }
    return res;
}

// --gi-color-bleed. The gathered HDR already carries visible bounces
// from previous frames. For unresolved directions, replace the albedo-only
// AO return with a diffuse cavity estimate seeded by that measured light B.
// With local reflectance rho and hidden solid angle h, orders 2 and up are
// B*(h*rho) + B*(h*rho)^2 + ... . Use a shared scale to preserve hue.
// The energy removed from the analytic approximation (w) pays for the
// new return (rgb) after the receiver multiplies both by diffuse.
// Zero measured flux keeps the fallback. Neither term adds a second sky.
fn gi_cavity_return(gather: vec4f, diffuse: vec3f, analytic: vec3f) -> vec4f {
    // An open hemisphere or zero incident flux makes every order vanish.
    if (transport_fast() && (gather.a >= 1.0 || all(gather.rgb <= vec3f(0.0)))) {
        return vec4f(0.0);
    }
    let rho = clamp(diffuse, vec3f(0.0), vec3f(0.8));
    let q = rho * saturate(1.0 - gather.a);
    let orders = max(gather.rgb, vec3f(0.0)) * q / (vec3f(1.0) - q);
    let capacity = dot(diffuse, max(analytic, vec3f(0.0)));
    let measured = dot(diffuse, orders);
    let total = max(measured + capacity, 1e-8);
    return vec4f(orders * (capacity / total), measured / total);
}

/// (`--ao-albedo`, SF_AO_ALBEDO) the same fit at the surface's own diffuse
/// albedo, per channel (Jimenez, Wu, Pesce and Jarabo, "Practical Real-Time
/// Strategies for Accurate Indirect Occlusion", 2016, eq. 10: the light the
/// occluded hemisphere's surfaces pass on, taken at the albedo of the surface
/// itself, its surroundings assumed alike). The city's surfaces are 0.1-0.4,
/// not the JS's 0.7: a corner keeps less of its sky light (a visibility of
/// 0.3 keeps 0.37 at 0.25, 0.57 at 0.7) and a coloured one takes its colour.
fn ao_multi_bounce_albedo(v: f32, al: vec3<f32>) -> vec3<f32> {
// sf:LIGHT_FIELD-
    let a = 2.0404 * al - 0.3324;
    let b = -4.7951 * al + 0.6417;
    let c = 2.7552 * al + 0.6903;
    return max(vec3<f32>(v), ((v * a + b) * v + c) * v);
// sf:LIGHT_FIELD+
    // (`--light-field`) the visibility holds the cache's share of the open light, whose
    // interreflection is in the cache's own bounce (light_field.wgsl): no fit on top.
    return vec3<f32>(v);
// sf:end
}

// Which of the occlusion pass's additions run (look.ao_params.w: bit 0 the
// sun bounce, bit 1 the albedo's multi-bounce; bit 4 the sun bounce's reach,
// surfaces_ao_sun.wgsl).
fn ao_run(bit: u32) -> bool {
    return (u32(look.ao_params.w + 0.5) & bit) != 0u;
}

/// Jimenez et al.'s multi-bounce fit (the JS's `multiBounceAlbedo` 0.7).
fn ao_multi_bounce(v: f32) -> f32 {
// sf:LIGHT_FIELD-
    let al = 0.7;
    let a = 2.0404 * al - 0.3324;
    let b = -4.7951 * al + 0.6417;
    let c = 2.7552 * al + 0.6903;
    return max(v, ((v * a + b) * v + c) * v);
// sf:LIGHT_FIELD+
    // (`--light-field`) as `ao_multi_bounce_albedo`: the cache carries the interreflection
    return v;
// sf:end
}
