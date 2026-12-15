// Optional group 0 binding on the two draw paths with material atlases.
// Coordinates and gradients are captured before per-material control flow.
@group(0) @binding(42) var pbr_maps: texture_2d_array<f32>;
var<private> pbr_uv: vec2f;
var<private> pbr_dx: vec2f;
var<private> pbr_dy: vec2f;
var<private> pbr_uv1: vec2f;
var<private> pbr_dx1: vec2f;
var<private> pbr_dy1: vec2f;
var<private> pbr_px: vec3f;
var<private> pbr_py: vec3f;
var<private> pbr_dielectric: f32 = 1.;

// Four vec4s per trailing storage row. Material IDs are unchanged.
fn pbr_uv_pair(id: u32) -> vec4f {
    let row = materials[arrayLength(&materials) - 1u - id / 4u];
    switch (id & 3u) {
        case 0u: { return row.base; }
        case 1u: { return row.emissive; }
        case 2u: { return row.params; }
        default: { return vec4f(bitcast<f32>(row.layer), bitcast<f32>(row.flags), row.rough_flatten, row.thin_absorption); }
    }
}

fn pbr_second_uv(uv: vec2f, dx: vec2f, dy: vec2f) {
    pbr_uv1 = uv;
    pbr_dx1 = dx;
    pbr_dy1 = dy;
}

fn pbr_coordinates(uv: vec2f, dx: vec2f, dy: vec2f, px: vec3f, py: vec3f) {
    pbr_px = px;
    pbr_py = py;
    pbr_uv = uv;
    pbr_dx = dx;
    pbr_dy = dy;
    let det = dx.x * dy.y - dy.x * dx.y;
    if (abs(det) > 1e-16) {
        pbr_grain = (px * dy.y - py * dx.y) / det;
    }
}

fn pbr_tap(desc: Material) -> vec4f {
    let m = mat2x2f(desc.base.xz, desc.base.yw);
    let second = desc.params.w == 1.;
    let st = m * select(pbr_uv, pbr_uv1, second) + desc.emissive.xy;
    let dx = m * select(pbr_dx, pbr_dx1, second);
    let dy = m * select(pbr_dy, pbr_dy1, second);
    let wrap = desc.params.yz;
    // The default sampler repeats on both axes. Only clamped and
    // mirrored coordinates need a texel-footprint inset at the seam.
    var uv = fract(st);
    if (any(wrap != vec2f(0.))) {
        let mirrored = 1. - abs(fract(st * 0.5) * 2. - 1.);
        let size = vec2f(textureDimensions(pbr_maps));
        let rho = max(length(dx * size), length(dy * size));
        let edge = min(vec2f(0.5), 0.5 * max(1., rho) / size);
        uv = select(uv, clamp(select(st, mirrored, wrap == vec2f(2.)), edge, 1. - edge), wrap != vec2f(0.));
    }
    return textureSampleGrad(pbr_maps, kit_sampler, uv, i32(desc.params.x), dx, dy);
}

// Build the tangent basis from this slot's transformed UV gradients. Keep
// mirrored islands left-handed and leave the normal alone on singular UVs.
fn pbr_frame(desc: Material, n: vec3f) -> mat2x3f {
    let m = mat2x2f(desc.base.xz, desc.base.yw);
    let dx = m * select(pbr_dx, pbr_dx1, desc.params.w == 1.);
    let dy = m * select(pbr_dy, pbr_dy1, desc.params.w == 1.);
    let det = dx.x * dy.y - dy.x * dx.y;
    if (abs(det) > 1e-16) {
        let axis = (pbr_px * dy.y - pbr_py * dx.y) / det;
        let ortho = axis - n * dot(n, axis);
        if (dot(ortho,ortho) > 1e-12) {
            let t = normalize(ortho);
            let b = cross(n,t);
            let v = (pbr_py * dx.x - pbr_px * dy.x) / det;
            return mat2x3f(t, b * select(1., -1., dot(b,v) < 0.));
        }
    }
    return mat2x3f(vec3f(0.),vec3f(0.));
}

fn pbr_bump(desc: Material, texel: vec3f, n: vec3f) -> vec3f {
    let frame_uv = pbr_frame(desc,n);
    if (dot(frame_uv[0],frame_uv[0]) == 0.) { return n; }
    let local = (texel * 2. - 1.) * vec3f(desc.emissive.zz, 1.);
    let bumped = frame_uv * local.xy + n * local.z;
    if (dot(bumped,bumped) > 1e-10) { return normalize(bumped); }
    return n;
}

// Core maps affect the surface before the lighting pass computes F0 and the
// reflection direction. False indicates a masked fragment.
fn pbr_core(record: u32, s: ptr<function, Surface>, m: ptr<function, Material>) -> bool {
    let count = u32(-1 - materials[record].layer);
    for (var i = 0u; i < count; i++) {
        let desc = materials[record + 1u + i];
        let kind = u32(desc.emissive.w);
        if (kind < 14u || kind > 18u) { continue; }
        let texel = pbr_tap(desc);
        switch kind {
            case 14u: {
                (*s).albedo *= texel.rgb;
                (*m).base *= vec4f(texel.rgb, 1.);
                if (desc.rough_flatten >= 0.) {
                    if ((*m).base.a * texel.a < desc.rough_flatten) { return false; }
                    (*s).alpha = 1.;
                } else if (desc.rough_flatten == -1.) {
                    (*s).alpha *= texel.a;
                }
            }
            case 15u: {
                (*s).rough *= texel.g;
                (*s).metal *= texel.b;
                pbr_dielectric = 1. - clamp((*s).metal, 0., 1.);
            }
            case 16u: { (*s).n = pbr_bump(desc, texel.xyz, (*s).n); }
            case 17u: { (*s).ao *= mix(1., texel.r, desc.emissive.z); }
            case 18u: { (*m).emissive *= vec4f(texel.rgb, 1.); }
            default: {}
        }
    }
    return true;
}

// Slots follow eo_assets::material_extensions::MapKind. A colour texture
// is converted to linear before filtering. Only RGB receives this conversion.
fn pbr_apply_maps(record: u32, finish: ptr<function, Material>, volume: ptr<function, Material>, coat_n: ptr<function, vec3f>) {
    let count = u32(-1 - (*volume).layer);
    for (var i = 0u; i < count; i++) {
        let desc = materials[record + 1u + i];
        let kind = u32(desc.emissive.w);
        if ((kind >= 14u && kind <= 18u) || kind == 21u) { continue; }
        let texel = pbr_tap(desc);
        switch kind {
            case 0u: { (*finish).base.w *= texel.a; }
            case 1u: { (*finish).base *= vec4f(texel.rgb, 1.); }
            case 2u: { (*finish).emissive.x *= texel.r; }
            case 3u: { (*finish).emissive.y *= texel.g; }
            case 4u: {
                if (PBR_COAT) { *coat_n = pbr_bump(desc, texel.xyz, *coat_n); }
            }
            case 5u: {
                let basis = pbr_frame(desc, *coat_n);
                if (dot(basis[0],basis[0]) > 0.) { pbr_grain = basis[0]; }
                let dir = texel.xy * 2. - 1.;
                (*finish).emissive.z *= texel.b;
                if (dot(dir,dir) > 1e-8) { (*finish).emissive.w += atan2(dir.y, dir.x); }
                if (dot(cross(*coat_n, pbr_grain), basis[1]) < 0.) {
                    (*finish).emissive.w = -(*finish).emissive.w;
                }
            }
            case 6u: { (*finish).params *= vec4f(texel.rgb, 1.); }
            case 7u: { (*finish).params.w *= texel.a; }
            case 8u: { (*volume).emissive.y *= texel.r; }
            case 9u: { (*volume).emissive.z *= texel.g; }
            case 10u: { (*volume).params.x *= texel.r; }
            case 11u: { (*volume).params.w = mix((*volume).params.z, (*volume).params.w, texel.g); }
            case 12u: { (*volume).thin_absorption *= texel.a; }
            case 13u: {
                (*finish).rough_flatten *= texel.r;
                (*finish).thin_absorption *= texel.g;
                (*volume).rough_flatten *= texel.b;
            }
// sf:PBR_SUBSURFACE+
            case 19u: { pbr_scatter.w *= texel.a; }
            case 20u: { pbr_scatter *= vec4f(texel.rgb, 1.); }
// sf:end
            default: {}
        }
    }
    // Only the dielectric portion of a metalness map can transmit.
    (*volume).emissive.y *= pbr_dielectric;
}
