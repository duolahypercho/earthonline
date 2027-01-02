// (`--rt-gi`, `--rt-reflect`, `--rt-shadows`; rt_composite.rs) The deferred
// composite of the traced passes: a full-screen pass over the HDR target after
// the traces, in the frame they were traced (no reprojection, no lag), before
// anything the city's opaque pass did not shade is drawn (props, agents, the
// far layer, the sky, the glass). rt_composite.rs prepends look_common_source().
//
// Per pixel the city pass left a G-buffer (rt_gi_use.wgsl). The pass adds,
// where a traced result covers the pixel (its half-resolution texels whose
// depth is this surface's) and before its fade:
//  * the diffuse light (`--rt-gi`): w x (b x E x ao' - a), E the traced
//    irradiance (the traced sky and bounce, the rig's ambient, the
//    environment by the traced open share), ao' the screen-space visibility
//    with params.x of it kept;
//  * the reflection (`--rt-reflect`, `--glass-rt`): w x (d x L - c), L the
//    traced radiance along the surface's reflection lobe (a hit's light, or
//    the sky);
//  * the primary sun shadow (`--rt-shadows`): fade x k.rgb x (vis_rt - k.a),
//    replacing raster CSM + contact shadow visibility with hardware RT solar
//    disc visibility without double-shadowing or albedo re-evaluation.

struct RtCompositeView {
    // x how much of the screen-space occlusion stays on the diffuse (0:
    // replaced by the traced visibility), y the diffuse light's weight, z the
    // view depth it starts fading out at, w where it is gone
    gi: vec4<f32>,
    // the reflection's: x 1 when full-res glass reflection (`rc_glass_refl`) is bound,
    // y its weight, z its fade start, w its fade end
    refl: vec4<f32>,
    // xy the results' size (half resolution), zw the output's
    size: vec4<f32>,
    // x diffuse mode, y 1 + trace roughness limit when active, z EO_RT_GI_DEBUG
    // (1 the traced diffuse light alone, 2 the open share, 3 the traced
    // irradiance), w EO_RT_REFLECT_DEBUG (1 the traced reflection alone, 2 its
    // radiance, 3 the rig's reflection it replaces)
    misc: vec4<f32>,
    // (`--rt-shadows`) x 1 when active, y weight, z fade start (m), w fade end (m)
    shadow: vec4<f32>,
    // (`--rt-shadows`) x EO_RT_SHADOW_DEBUG (1 vis_rt, 2 vis_csm, 3 diff, 4 blocker dist),
    // y shadow ray reach (m), z (`--radiance-cache`) 1 when DDGI active, w EO_RC_DEBUG
    shadow_dbg: vec4<f32>,
    // (`--underwater-gi-atten`) x sea_level_y (m), y active (1/0), z waterline blend half-width (m), w scatter gain
    water_gi: vec4<f32>,
    // (`--restir-di`) x restir_on (0 off, 1 full gb_b, 2 compact 3x-packed gb_b), y weight, zw spare
    restir: vec4<f32>,
// sf:INTERIOR_PBR+
    // (`--interior-pbr`) the market's enclosure (rt_scene.wgsl `RtInteriorParams`): xy origin_xz,
    // zw extent_xz; the inverse basis (xy inv_x, zw inv_z); x floor_y, y ceiling_y, z 1 when set
    int_origin_extent: vec4<f32>,
    int_inv_basis: vec4<f32>,
    int_y_active: vec4<f32>,
// sf:end
// sf:PT_RESTIR_DI+
    // (`--pt-restir-di`) x active (1/0), y weight, z fade start (m), w fade end (m)
    di: vec4<f32>,
// sf:end
};

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<uniform> rc_view: RtCompositeView;
@group(0) @binding(2) var rc_gb_a: texture_2d<f32>;
@group(0) @binding(3) var rc_gb_b: texture_2d<f32>;
@group(0) @binding(4) var rc_gb_n: texture_2d<f32>;
@group(0) @binding(5) var rc_depth: texture_depth_2d;
@group(0) @binding(6) var rc_gi: texture_2d<f32>;
@group(0) @binding(7) var rc_gi_z: texture_2d<f32>;
@group(0) @binding(8) var rc_gb_c: texture_2d<f32>;
@group(0) @binding(9) var rc_gb_d: texture_2d<f32>;
@group(0) @binding(10) var rc_refl: texture_2d<f32>;
@group(0) @binding(11) var rc_refl_z: texture_2d<f32>;
@group(0) @binding(12) var rc_glass_refl: texture_2d<f32>;
@group(0) @binding(13) var rc_gb_k: texture_2d<f32>;
@group(0) @binding(14) var rc_shadow: texture_2d<f32>;
@group(0) @binding(15) var rc_shadow_z: texture_2d<f32>;
// sf:RESTIR_DI+
@group(0) @binding(17) var rc_restir_di: texture_2d<f32>;
// sf:end
// sf:PT_RESTIR_DI+
@group(0) @binding(18) var rc_di: texture_2d<f32>;
@group(0) @binding(19) var rc_di_z: texture_2d<f32>;
// sf:end

// The two alpha bits of rc_gb_n encode 0 sky/unshaded, 1 opaque person,
// 2 other opaque, 3 architectural glass. A direct load returns code / 3.
// A person receives GI, shadows and reflections like any opaque surface.
// Enclosure alone cannot assign floor wax or architectural glaze to it.
const RC_GLASS_ALPHA: f32 = 0.85;

@vertex
fn rc_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// look_light.wgsl `lk_sh` (the environment's irradiance at n).
fn rc_sh(n: vec3<f32>) -> vec3<f32> {
    let x = n.x;
    let y = n.y;
    let z = n.z;
    var e = look.sh[0].xyz * 0.282095;
    e = e + look.sh[1].xyz * (0.488603 * y) + look.sh[2].xyz * (0.488603 * z) + look.sh[3].xyz * (0.488603 * x);
    e = e + look.sh[4].xyz * (1.092548 * x * y) + look.sh[5].xyz * (1.092548 * y * z) + look.sh[6].xyz * (0.315392 * (3.0 * z * z - 1.0));
    e = e + look.sh[7].xyz * (1.092548 * x * z) + look.sh[8].xyz * (0.546274 * (x * x - y * y));
    return max(e, vec3<f32>(0.0));
}

// sf:LIGHT_FIELD&STABLE_INDIRECT+
// A one-pixel bevel can fall entirely between two rows of GI samples.
// Estimate support from full-rate normals, independently of the even/odd
// pixel that happened to supply this frame's half-rate light.
fn rc_edge_support(n: vec3f, l: vec3f, r: vec3f, u: vec3f, d: vec3f) -> vec2f {
    let x = vec2f(dot(n, l), dot(n, r));
    let y = vec2f(dot(n, u), dot(n, d));
    let agreement = min(min(x.x, x.y), min(y.x, y.y));
    let edge = 1. - smoothstep(.4, .92, agreement);
    // Extend the search only for a narrow face between parallel surfaces.
    let tx = min(dot(l, r), 1. - max(x.x, x.y));
    let ty = min(dot(u, d), 1. - max(y.x, y.y));
    return vec2f(edge, smoothstep(.6, .9, max(tx, ty)));
}

fn rc_edge_weight(n: vec3f, other: vec3f, delta: vec3f, thin: f32) -> f32 {
    // Metric bounds. An ordinary corner stays on one plane. On an
    // unresolved ridge use a short same-facing estimate like rc_room_edge.
    let facing = smoothstep(.95, .99, dot(n, other));
    let off = abs(dot(delta, n));
    let dist = length(delta);
    let plane = mix(.012, .08, thin);
    let reach = mix(.08, .22, thin);
    let limit = (1. - smoothstep(.8 * plane, plane, off)) * (1. - smoothstep(.7 * reach, reach, dist));
    return facing * limit * exp(-dist / mix(.045, .14, thin));
}

// A resolved narrow face has a different normal on *both* sides of
// its short axis. At an ordinary corner one side is still the receiver.
// Return the degree of isolation across x and y separately.
fn rc_strip_support(n: vec3f, l: vec3f, r: vec3f, u: vec3f, d: vec3f) -> vec2f {
    let same = vec2f(max(dot(n, l), dot(n, r)), max(dot(n, u), dot(n, d)));
    return 1. - smoothstep(vec2f(.65), vec2f(.95), same);
}

// A single change of plane can also be a bevel, wider than the
// six-pixel stencil on one side. The intersection of the two faces
// projects to a line. Its plane through the eye is perpendicular to
// both the view ray and the intersection. Reversing the faces flips
// the sign but preserves the sampling direction.
fn rc_crease(at: vec3f, n: vec3f, l: vec3f, r: vec3f, u: vec3f, d: vec3f) -> vec4f {
    let x = select(l, r, dot(n, r) < dot(n, l));
    let y = select(u, d, dot(n, d) < dot(n, u));
    let other = select(x, y, dot(n, y) < dot(n, x));
    let plane = other * dot(n, at) - n * dot(other, at);
    let strip = rc_strip_support(n, l, r, u, d);
    // A parallel neighbour supplies no tangent. Keep the original
    // two-sided support in that case instead of smoothing a flat wall.
    let valid = dot(plane, plane) > 1e-6;
    let strength = select(max(strip.x, strip.y), 1. - smoothstep(.65, .95, dot(n, other)), valid);
    return vec4f(select(n, plane, valid), strength);
}

// Step along the projected contour without crossing the bevel.
fn rc_strip_offset(i: i32, j: i32, gradient: vec2f, vertical: bool) -> vec2i {
    let g = select(gradient.yx, gradient, vertical);
    let slope = clamp(-g.y / select(1., g.x, abs(g.x) > 1e-7), -1., 1.);
    let offset = vec2i(i + i32(round(slope * f32(j))), j);
    return select(offset.yx, offset, vertical);
}

// Interleave columns along the face. Sparse rows five cells apart
// alias sloping receivers as they move across the half-resolution grid.
// Opposite taps stay paired and the gather still costs 13 x 5 taps.
fn rc_strip_tap(i: i32, j: i32, gradient: vec2f, vertical: bool) -> vec2i {
    return rc_strip_offset(i, 2 * j + i, gradient, vertical);
}

// Follow the face for up to the existing unresolved-ridge reach, but
// keep the 12 mm plane tolerance of a resolved edge.
fn rc_strip_weight(n: vec3f, other: vec3f, delta: vec3f) -> f32 {
    let facing = smoothstep(.985, .99, dot(n, other));
    let plane = 1. - smoothstep(.006, .012, abs(dot(delta, n)));
    let dist = length(delta);
    return facing * plane * (1. - smoothstep(.15, .21, dist)) * exp(-dist / .12);
}

// A receiver that traced its own rays has no shared probe key. The
// guarded GI filter passes those samples through, even when they lie
// between parallel faces and the normal tests see no silhouette.
fn rc_isolated_receiver(interior: bool, key: f32, owned: bool) -> bool {
    return interior && key == 0. && owned;
}

// A probe interpolates up to four estimates. Favor those samples only
// after the plane and normal tests. Keep geometric coverage separate so
// a single distant sample cannot fill a gap by itself.
fn rc_indirect_confidence(isolated: bool, has_probe: bool) -> f32 {
    return select(1., 4., isolated && has_probe);
}

fn rc_indirect_resolve(base: vec3f, sum: vec3f, weight: f32, coverage: f32, edge: f32, isolated: bool) -> vec3f {
    let strength = select(edge, 1., isolated);
    return mix(base, sum / max(weight, 1e-5), strength * smoothstep(.25, 1.5, coverage));
}

fn rc_edge_irradiance(p: vec2i, at: vec3f, n: vec3f, kind: f32, base: vec3f, interior: bool) -> vec3f {
    let fd = vec2i(rc_view.size.zw);
    if (kind < .5 || kind >= RC_GLASS_ALPHA || any(p < vec2i(1)) || any(p >= fd - 1)) {
        return base;
    }
    let left = textureLoad(rc_gb_n, p - vec2i(1, 0), 0).xyz * 2. - 1.;
    let right = textureLoad(rc_gb_n, p + vec2i(1, 0), 0).xyz * 2. - 1.;
    let up = textureLoad(rc_gb_n, p - vec2i(0, 1), 0).xyz * 2. - 1.;
    let down = textureLoad(rc_gb_n, p + vec2i(0, 1), 0).xyz * 2. - 1.;
    let support = rc_edge_support(n, left, right, up, down);
    var narrow = 0.;
    var tangent_plane = n;
    // Steer from the stronger crease at one pixel or three GI cells.
    // Only the receiving surface contributes light, using the existing
    // depth, probe ownership and distance checks below.
    if (interior) {
        let dx = vec2i(6, 0);
        let dy = vec2i(0, 6);
        let l = textureLoad(rc_gb_n, max(p - dx, vec2i(0)), 0).xyz * 2. - 1.;
        let r = textureLoad(rc_gb_n, min(p + dx, fd - 1), 0).xyz * 2. - 1.;
        let u = textureLoad(rc_gb_n, max(p - dy, vec2i(0)), 0).xyz * 2. - 1.;
        let d = textureLoad(rc_gb_n, min(p + dy, fd - 1), 0).xyz * 2. - 1.;
        let outer = rc_crease(at, n, l, r, u, d);
        let inner = rc_crease(at, n, left, right, up, down);
        let crease = select(outer, inner, inner.w > outer.w);
        tangent_plane = crease.xyz;
        narrow = crease.w;
    }
    let hd = vec2i(rc_view.size.xy);
    let center = min(p / 2, hd - 1);
    // Probe keys describe the sample at 2*center. Only apply that key
    // to a receiver it owns. Gaps use the geometric checks above.
    // lp:edge let owner = textureLoad(rc_gi_z, center, 0);
    // lp:edge let owned = lp_owns(owner.w, vec2u(p), vec2u(fd));
    // lp:edge let linked = owner.z > 0. && owned;
    var isolated = false;
    // lp:edge isolated = rc_isolated_receiver(interior, owner.z, owned);
    let edge = max(support.x, narrow);
    if (!isolated && edge <= 0.) { return base; }
    let gradient = vec2f(dot(tangent_plane, look.inv_view_proj[0].xyz), -dot(tangent_plane, look.inv_view_proj[1].xyz)) / vec2f(fd);

    // The usual two-cell radius can stay entirely inside a rejected
    // probe footprint. Expand only on a resolved plane. Strips and
    // subpixel ridges already have their own directional search.
    let stride = select(1, 3, support.y > .5);
    var sum = vec3f(0.);
    var weight = 0.;
    var coverage = 0.;
    let width = select(2, 5, isolated && narrow <= 0. && stride == 1);
    let extent = select(width, 6, narrow > 0.);
    for (var j = -extent; j <= extent; j++) {
        for (var i = -width; i <= width; i++) {
            var q = center + stride * vec2i(i, j);
            if (narrow > 0.) {
                q = center + rc_strip_tap(i, j, gradient, abs(gradient.x) >= abs(gradient.y));
            }
            if (any(q < vec2i(0)) || any(q >= hd)) { continue; }
            let g = textureLoad(rc_gb_n, q * 2, 0);
            let other = g.xyz * 2. - 1.;
            if (abs(g.a - kind) > .1 || dot(n, other) <= .95) { continue; }
            let z = textureLoad(rc_gi_z, q, 0);
            if (!(z.x > 0.)) { continue; }
            // lp:edge if (linked && any(q != center) && !lp_common(owner.z, z.z, vec2u(fd))) { continue; }
            // Sample positions in rt_gi come from full pixel 2q.
            let uv = (vec2f(q * 2) + .5) / vec2f(fd);
            let ray = (look.inv_view_proj * vec4f(uv * vec2f(2., -2.) + vec2f(-1., 1.), 1., 1.)).xyz;
            let delta = ray * (z.x / max(dot(ray, look.cam_fwd.xyz), 1e-6)) - at;
            var w = rc_edge_weight(n, other, delta, support.y);
            if (narrow > 0.) { w = rc_strip_weight(n, other, delta); }
            coverage += w;
            // lp:edge w *= rc_indirect_confidence(isolated, z.z > 0.);
            sum += w * textureLoad(rc_gi, q, 0).rgb;
            weight += w;
        }
    }
    // Fade back to the normal resolve as support runs out.
    return rc_indirect_resolve(base, sum, weight, coverage, edge, isolated);
}
// sf:end

// surfaces_ao_use.wgsl `ao_multi_bounce`.
fn rc_multi_bounce(v: f32) -> f32 {
    let al = 0.7;
    let a = 2.0404 * al - 0.3324;
    let b = -4.7951 * al + 0.6417;
    let c = 2.7552 * al + 0.6903;
    return max(v, ((v * a + b) * v + c) * v);
}

// A half-resolution result at full-resolution pixel p: its 2 x 2 texels round
// the pixel, bilinear, each refused where its depth is not view depth vd
// (w 0: none).
struct RcSample {
    v: vec4<f32>,
    w: f32,
    directional: f32,
};

fn rc_value(value: vec4f, coverage: f32) -> RcSample {
    return RcSample(value, coverage, 1.);
}
// sf:INTERIOR_PBR+

// (`--interior-pbr`) The market's enclosure [0..1] (rt_scene.wgsl `rt_in_interior_enclosure`).
fn rc_in_interior(p: vec3<f32>) -> f32 {
    if (rc_view.int_y_active.z < 0.5) {
        return 0.0;
    }
    let dp = p.xz - rc_view.int_origin_extent.xy;
    let lx = dot(dp, rc_view.int_inv_basis.xy);
    let lz = dot(dp, rc_view.int_inv_basis.zw);
    let w = rc_view.int_origin_extent.z;
    let d = rc_view.int_origin_extent.w;
    let y0 = rc_view.int_y_active.x;
    let y1 = rc_view.int_y_active.y;
    let sx = smoothstep(0.05, 0.30, lx) * (1.0 - smoothstep(w - 0.30, w - 0.05, lx));
    let sz_front = smoothstep(0.05, 2.2, lz);
    let sz_back = 1.0 - smoothstep(d - 0.30, d - 0.05, lz);
    let sy = smoothstep(y0 - 0.4, y0 - 0.05, p.y) * (1.0 - smoothstep(y1 + 0.02, y1 + 0.30, p.y));
    return sx * sz_front * sz_back * sy;
}
// sf:end

// sf:RT_REFINE-
fn rc_upsample(t: texture_2d<f32>, tz: texture_2d<f32>, p: vec2<i32>, vd: f32, project_lobe: bool) -> RcSample {
// sf:RT_REFINE+
// (`--rt-refine`) joint-bilateral by depth (tighter up close) and by the normal `n_full`: no bleed
// round a wall's foot or a shelf's edge.
fn rc_upsample(t: texture_2d<f32>, tz: texture_2d<f32>, p: vec2<i32>, vd: f32, n_full: vec3<f32>, project_lobe: bool) -> RcSample {
    let fd = vec2<i32>(rc_view.size.zw);
    let z_tol = 0.04 * vd + min(0.15, 0.025 * vd + 0.010);
// sf:end
    let hd = vec2<i32>(rc_view.size.xy);
// sf:STABLE_REFLECTIONS+
    // Only the reflection trace uses the first pixel in each 2x2 block.
    let f = vec2f(p) * 0.5 - select(0., 0.25, project_lobe);
// sf:STABLE_REFLECTIONS-
    let f = (vec2<f32>(p) + 0.5) * 0.5 - 0.5;
// sf:end
    let base = vec2<i32>(floor(f));
    let fr = f - floor(f);
    var s = vec4<f32>(0.0);
    var wsum = 0.0;
    var angular = 0.;
    var directional_weight = 0.;
// sf:SURFACE_LIGHTING+
    var finish = 0.;
    if (project_lobe && rc_view.misc.y > 0.5) {
        finish = textureLoad(rc_gb_c, p, 0).a;
    }
// sf:end
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(base + o, vec2<i32>(0), hd - 1);
        let depth_info = textureLoad(tz, q, 0);
        let z = depth_info.r;
// sf:RT_REFINE-
        if (z < 0.0 || abs(z - vd) > 0.04 * vd + 0.15) {
            continue;
        }
        let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4;
// sf:RT_REFINE+
        if (z < 0.0 || abs(z - vd) > z_tol) {
            continue;
        }
        let gnq = textureLoad(rc_gb_n, min(q * 2, fd - 1), 0);
        let nq = normalize(gnq.xyz * 2.0 - 1.0);
        let nw = select(1e-4, max(pow(max(dot(n_full, nq), 0.0), 6.0), 1e-4), gnq.a >= 0.25);
        let bw = (select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4) * nw;
// sf:end
        s = s + textureLoad(t, q, 0) * bw;
        wsum = wsum + bw;
// sf:SURFACE_LIGHTING+
        // Combine incident irradiance on the geometric support above.
        // The projected reflected lobe also depends on the receiver.
        if (finish > 0.) {
            let adjacent = textureLoad(rc_gb_c, q * 2, 0).a;
            let support = bw * lk_lobe_support(finish, adjacent);
            angular += depth_info.g * support;
            directional_weight += support;
        }
// sf:end
    }
// sf:RT_REFINE-
    if (wsum <= 1e-3) {
// sf:RT_REFINE+
    if (wsum <= 1e-6) {
// sf:end
        return rc_value(vec4<f32>(0.0), 0.0);
    }
// sf:SURFACE_LIGHTING+
    let ratio = select(1., angular / max(directional_weight, 1e-6), directional_weight > 1e-6);
    return RcSample(s / wsum, 1.0, ratio);
// sf:SURFACE_LIGHTING-
    return RcSample(s / wsum, 1.0, angular / wsum);
// sf:end
}
// sf:PATH_TRACE|PT_RESTIR_DI|RESTIR_DI|LAKE_REFLECTIONS|CACHE_VISIBILITY+

// Camera-relative point at the actual full-resolution sample of a half-res ray.
fn rc_ray_rel(hp: vec2<i32>, vd: f32) -> vec3<f32> {
    let dims = rc_view.size.zw;
    let uv = (vec2<f32>(hp * 2) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    let w = look.inv_view_proj * ndc;
    let dir = w.xyz / w.w;
    return dir * (vd / max(dot(dir, look.cam_fwd.xyz), 1e-6));
}
// sf:LAKE_REFLECTIONS+

// Close to the horizon adjacent pixels on one level lake can be tens of
// metres apart along the view. The usual 4% view-depth test then rejects
// both neighbours on every odd row. Compare heights on the lake plane
// instead. Shading normals carry ripples and cannot define that plane.
fn rc_lake_reflection(p: vec2<i32>, height: f32) -> RcSample {
    // rr_trace samples pixel 2*q. Even pixels keep their exact ray.
    let f = vec2<f32>(p) * 0.5;
    let hd = vec2<i32>(rc_view.size.xy);
    let base = min(vec2<i32>(f), hd - 1);
    let fr = fract(f);
    var s = vec4<f32>(0.0);
    var total = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let w = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
        let q = base + o;
        if (w <= 0.0 || any(q >= hd)) {
            continue;
        }
        let z = textureLoad(rc_refl_z, q, 0).r;
        if (z < 0.0 || textureLoad(rc_gb_c, q * 2, 0).a >= 0.0) {
            continue;
        }
        // Allow one centimetre of depth reconstruction error.
        if (abs(rc_ray_rel(q, z).y - height) > 0.01) {
            continue;
        }
        s += w * textureLoad(rc_refl, q, 0);
        total += w;
    }
    if (total == 0.0) {
        return rc_value(vec4<f32>(0.0), 0.0);
    }
    return rc_value(s / total, 1.0);
}
// sf:PATH_TRACE|PT_RESTIR_DI|RESTIR_DI+

// Joint-bilateral (exact plane-distance + normal) upsample for half-res
// demodulated path-traced irradiance. Using plane distance `abs(dot(pq - p0, n_full))`
// prevents distant buildings from merging at grazing angles while keeping corners crisp.
fn rc_upsample_pt(t: texture_2d<f32>, tz: texture_2d<f32>, p: vec2<i32>, vd: f32, p0: vec3<f32>, n_full: vec3<f32>) -> RcSample {
    let fd = vec2<i32>(rc_view.size.zw);
    let hd = vec2<i32>(rc_view.size.xy);
    let plane_tol = 0.12 + 0.012 * vd;
    // Matches `pt_pos(hp * 2)` exact sample center (`hp + 0.25` in half-res coords).
    let f = (vec2<f32>(p) + 0.5) * 0.5 - 0.25;
    let base = vec2<i32>(floor(f));
    let fr = f - floor(f);
    var s = vec4<f32>(0.0);
    var wsum = 0.0;
    var best_q = clamp(base, vec2<i32>(0), hd - 1);
    var best_dist = 1e30;
    var any_valid = false;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(base + o, vec2<i32>(0), hd - 1);
        let z = textureLoad(tz, q, 0).r;
        if (z < 0.0) {
            continue;
        }
        let gnq = textureLoad(rc_gb_n, min(q * 2, fd - 1), 0);
        if (gnq.a < 0.25) {
            continue;
        }
        let nq = normalize(gnq.xyz * 2.0 - 1.0);
        let nd = dot(n_full, nq);
        if (nd < 0.6) {
            continue;
        }
        let pq = rc_ray_rel(q, z);
        let dist = abs(dot(pq - p0, n_full));
        if (dist < best_dist && dist <= plane_tol * 2.0) {
            best_dist = dist;
            best_q = q;
            any_valid = true;
        }
        if (dist > plane_tol) {
            continue;
        }
        let nw = pow(nd, 8.0);
        let bw = (select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4) * nw;
        s = s + textureLoad(t, q, 0) * bw;
        wsum = wsum + bw;
    }
    if (wsum <= 1e-6) {
        if (any_valid) {
            return rc_value(textureLoad(t, best_q, 0), 0.5);
        }
        return rc_value(vec4<f32>(0.0), 0.0);
    }
    return rc_value(s / wsum, smoothstep(0.0, 0.15, wsum));
}
// sf:end

// sf:INTERIOR_DAYLIGHT+
// Only the full-size sun result has in-scattering in B. Earlier half-size
// passes use B for variance. Never pull light across a foreground silhouette.
fn rc_room_shaft(p: vec2i, vd: f32, ray: vec3f) -> vec3f {
    let hi = vec2i(textureDimensions(rc_shadow)) - 1;
    var sum = 0.;
    var weight = 0.;
    for (var j = -1; j <= 2; j++) {
        for (var i = -1; i <= 2; i++) {
            let q = clamp(p + vec2i(i, j), vec2i(0), hi);
            let depth = textureLoad(rc_shadow_z, q, 0).x;
            let w = 1. - smoothstep(.01, .04, abs(depth - vd) / max(.1, vd));
            sum += w * textureLoad(rc_shadow, q, 0).z;
            weight += w;
        }
    }
    let tau = .001 * sum / max(weight, 1.);
    // Single scattering from the finite path, with the sky's aerosol phase.
    let g = clamp(look.beta_m.w, 0., .95);
    let mu = clamp(dot(ray, look.key_dir.xyz), -1., 1.);
    let q = max(1. + g * g - 2. * g * mu, .0001);
    let phase = (1. - g * g) / (4. * LK_PI * q * sqrt(q));
    return look.key.rgb * (look.key_dir.w * phase * (1. - exp(-tau)));
}
// sf:end

// Joint-bilateral depth + normal upsample for half-resolution RT sun shadows:
// always normal-aware (even without `--rt-refine`) so crisp contact shadows under
// wheels, feet, hydrants, poles, and kerbs never bleed across perpendicular surfaces.
fn rc_upsample_shadow(t: texture_2d<f32>, tz: texture_2d<f32>, p: vec2<i32>, vd: f32, n_full: vec3<f32>) -> RcSample {
    // (`--sun-footprint`) a full-resolution answer is read where it lies
    if (textureDimensions(t).x == textureDimensions(rc_gb_n).x) {
        if (textureLoad(tz, p, 0).r < 0.0) {
            return rc_value(vec4<f32>(0.0), 0.0);
        }
        return rc_value(textureLoad(t, p, 0), 1.0);
    }
    let fd = vec2<i32>(rc_view.size.zw);
    let hd = vec2<i32>(rc_view.size.xy);
    let z_tol = 0.03 * vd + min(0.10, 0.02 * vd + 0.008);
    let f = (vec2<f32>(p) + 0.5) * 0.5 - 0.5;
    let base = vec2<i32>(floor(f));
    let fr = f - floor(f);
    var s = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(base + o, vec2<i32>(0), hd - 1);
        let z = textureLoad(tz, q, 0).r;
        if (z < 0.0 || abs(z - vd) > z_tol) {
            continue;
        }
        let gnq = textureLoad(rc_gb_n, min(q * 2, fd - 1), 0);
        let nq = normalize(gnq.xyz * 2.0 - 1.0);
        let nw = select(1e-4, max(pow(max(dot(n_full, nq), 0.0), 8.0), 1e-4), gnq.a >= 0.25);
        let bw = (select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4) * nw;
        s = s + textureLoad(t, q, 0) * bw;
        wsum = wsum + bw;
    }
    if (wsum <= 1e-6) {
        return rc_value(vec4<f32>(0.0), 0.0);
    }
    return rc_value(s / wsum, 1.0);
}
fn rc_debug() -> bool {
// sf:RADIANCE_CACHE-
    return rc_view.misc.z > 0.5 || rc_view.misc.w > 0.5 || rc_view.shadow_dbg.x > 0.5;
// sf:RADIANCE_CACHE+
    return rc_view.misc.z > 0.5 || rc_view.misc.w > 0.5 || rc_view.shadow_dbg.x > 0.5 || rc_view.shadow_dbg.w > 0.5;
// sf:end
}

// sf:RESTIR_DI+

// All accepted taps, including the nearest fallback, are within this footprint.
// Clamp to the active rectangle, which can be smaller than the allocated texture.
fn rc_di_taps(p: vec2i, size: vec2i) -> array<vec4f, 4> {
    let hi = size - 1;
    let q = min(p / 2, hi);
    let q1 = min(q + 1, hi);
    return array<vec4f, 4>(
        textureLoad(rc_restir_di, q, 0),
        textureLoad(rc_restir_di, vec2i(q1.x, q.y), 0),
        textureLoad(rc_restir_di, vec2i(q.x, q1.y), 0),
        textureLoad(rc_restir_di, q1, 0),
    );
}

fn rc_di_has_light(taps: array<vec4f, 4>) -> bool {
    let top = max(taps[0].rgb, taps[1].rgb);
    let bottom = max(taps[2].rgb, taps[3].rgb);
    return any(max(top, bottom) > vec3f(0.));
}

// Joint-bilateral depth + normal upsample for half-resolution ReSTIR DI shadowed local-light
// diffuse irradiance (`rc_restir_di`). Matches `restir_di.wgsl`'s `fp = q * 2` sample grid and
// rejects depth/normal discontinuities so shadowed light never leaks across walls or corners.
fn rc_upsample_restir(p: vec2<i32>, vd: f32, n_full: vec3<f32>) -> RcSample {
    let fd = vec2<i32>(rc_view.size.zw);
    let hd = vec2<i32>(rc_view.size.xy);
    let z_tol = 0.05 * vd + 0.08;
    let f = vec2<f32>(p) * 0.5;
    let base = vec2<i32>(floor(f));
    let fr = f - floor(f);
    var s = vec4<f32>(0.0);
    var wsum = 0.0;
    var best_index = 0;
    // The nearest fallback shares this footprint. Fetch it once, even on
    // lit pixels. A debug view still needs coverage for dark surfaces.
    let taps = rc_di_taps(p, hd);
    // Black is a valid shadow. Only the surface tests can reject the footprint.
    let positive_tap = rc_di_has_light(taps);
    // di:proof rc_positive_tap = positive_tap;
    var best_score = 1e30;
    var any_fb = false;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(base + o, vec2<i32>(0), hd - 1);
        let fp = min(q * 2, fd - 1);
        let gnq = textureLoad(rc_gb_n, fp, 0);
        if (gnq.a < 0.25 || gnq.a >= RC_GLASS_ALPHA) {
            continue;
        }
        let dq = textureLoad(rc_depth, fp, 0);
        if (dq <= 0.0) {
            continue;
        }
        let uvq = (vec2<f32>(fp) + 0.5) / rc_view.size.zw;
        let w4q = look.inv_view_proj * vec4<f32>(uvq.x * 2.0 - 1.0, 1.0 - uvq.y * 2.0, dq, 1.0);
        let zq = dot(w4q.xyz / w4q.w, look.cam_fwd.xyz);
        let dz = abs(zq - vd);
        if (zq <= 0.0) {
            continue;
        }
        let nq = normalize(gnq.xyz * 2.0 - 1.0);
        let nd = dot(n_full, nq);
        if (nd > 0.5 && dz <= z_tol * 2.0) {
            let score = dz / max(z_tol, 1e-4) + (1.0 - nd) * 4.0;
            if (score < best_score) {
                best_score = score;
                best_index = k;
                any_fb = true;
            }
        }
        if (dz > z_tol || nd < 0.80) {
            continue;
        }
        let nw = pow(nd, 16.0);
        let zw = exp(-dz / max(0.025 * vd + 0.04, 1e-4));
        let bw = (select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4) * nw * zw;
        s = s + taps[k] * bw;
        wsum = wsum + bw;
        if (!positive_tap && wsum > 1e-6 && !rc_debug()) {
            return rc_value(vec4f(0.), 1.);
        }
    }
    if (wsum <= 1e-6) {
        if (any_fb) {
            // di:proof rc_nearest_di = true;
            return rc_value(taps[best_index], 1.0);
        }
        return rc_value(vec4<f32>(0.0), 0.0);
    }
    return rc_value(s / wsum, 1.0);
}
// sf:end

// sf:SURFACE_LIGHTING+
// As a reflected lobe broadens the filtered environment becomes its estimate.
// Match both value and slope at the configured trace boundary. A rejected
// ray always leaves the full raster reflection in place.
fn rc_ray_weight(rough: f32, limit: f32) -> f32 {
    var weight = 1.0 - smoothstep(max(limit - 0.10, 0.0), max(limit, 1e-5), rough);
    // lr:weight weight = lr_trace_share(rough, limit);
    return weight;
}
// sf:end
// sf:UNDERWATER_GI_ATTEN+
// (`--underwater-gi-atten`) Beer-Lambert RGB depth extinction and smooth waterline scattering
// for deferred GI composite: red absorbs fastest, green second, blue deepest. Sealed interior
// volumes (`in_box`, e.g. underground stations below sea level) are excluded.
const RC_UW_SIGMA: vec3<f32> = vec3<f32>(0.45, 0.15, 0.09);
const RC_UW_SCATTER_TINT: vec3<f32> = vec3<f32>(0.04, 0.16, 0.24);
const RC_UW_SCATTER_SIGMA: vec3<f32> = vec3<f32>(0.32, 0.13, 0.08);

fn rc_underwater_gi_atten(world: vec3<f32>, n: vec3<f32>, dry_irr: vec3<f32>, in_box: f32) -> vec3<f32> {
    let uw_mask = 1.0 - smoothstep(0.05, 0.35, in_box);
    if (rc_view.water_gi.y < 0.5 || uw_mask <= 0.001) {
        return dry_irr;
    }
    let wl_half = max(rc_view.water_gi.z, 0.05);
    let raw_depth = rc_view.water_gi.x - world.y;
    if (raw_depth <= -wl_half) {
        return dry_irr;
    }
    let submerge_w = smoothstep(-wl_half, wl_half, raw_depth) * uw_mask;
    let depth = max(raw_depth, 0.0);
    let trans = exp(-RC_UW_SIGMA * depth);
    let dry_luma = lk_luma(max(dry_irr, vec3<f32>(0.0)));
    let up_w = mix(0.28, 1.0, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    let scatter_gain = rc_view.water_gi.w;
    let scatter = RC_UW_SCATTER_TINT * (dry_luma * scatter_gain * up_w)
        * exp(-RC_UW_SCATTER_SIGMA * depth)
        * smoothstep(0.0, 1.5, depth);
    let uw_irr = dry_irr * trans + scatter;
    return mix(dry_irr, uw_irr, submerge_w);
}
// sf:end

struct RcOut {
    @location(0) color: vec4<f32>,
};

fn rc_receiver_radius(rel: vec3f) -> f32 {
    if (!lk_regional_view()) { return 0.; }
    return sqrt(lk_rt_radius_squared(rel));
}

// Apply the stronger of the view-depth and tangent-radius fades once.
// A reflection looking back into the cut keeps its full axial range.
fn rc_receiver_fade(limits: vec2f, vd: f32, radius: f32) -> f32 {
    let axial = lk_smooth(limits.x, limits.y, vd);
    if (radius <= limits.x) { return 1. - axial; }
    let radial = lk_smooth(limits.x, lk_rt_cut_end(limits.y), radius);
    return 1. - max(axial, radial);
}

@fragment
fn rc_fs(@builtin(position) frag: vec4<f32>) -> RcOut {
    let p = vec2<i32>(frag.xy);
    let gn = textureLoad(rc_gb_n, p, 0);
    // di:proof if (rc_counts.mode != 0u && gn.a < 0.25) { atomicAdd(&rc_counts.no_primary, 1u); }
    if (gn.a < 0.25) {
        discard;
    }
    let is_person = gn.a < 0.5;
    let dims = vec2<f32>(rc_view.size.zw);
    let d = textureLoad(rc_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / dims;
    let w4 = look.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let rel = w4.xyz / w4.w;
    let vd = dot(rel, look.cam_fwd.xyz);
    let radius = rc_receiver_radius(rel);
    let n_up = normalize(gn.xyz * 2.0 - 1.0);
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|RADIANCE_CACHE|UNDERWATER_GI_ATTEN+
    var in_box = 0.0;
// sf:end
// sf:INTERIOR_PBR+
    in_box = max(in_box, rc_in_interior(rel + look.cam_pos.xyz)); // (`--interior-pbr`) the market's enclosure
// sf:end
// sf:INTERIOR_VOLUMES_ALL+
    let in_iv = iv_eval(rel + look.cam_pos.xyz).seal_sky;
    in_box = max(in_box, in_iv); // (`--interior-volumes`) sealed interior volumes
// sf:end
    var add = vec3<f32>(0.0);
    var dbg = vec3<f32>(0.0);
    // The regular pass adds RGB with zero alpha. Only the replacing debug
    // pipeline needs coverage even for a term whose contribution is zero.
    let debug_view = rc_debug();
    var any_term = false;
    var rt_gi_applied = false;
// sf:SURFACE_LIGHTING+
    // Cosine-filtered incident light. A valid black field replaces a bright probe.
    var broad = vec4f(0.);
// sf:end
// sf:PATH_TRACE+
    if (rc_view.misc.x > 1.5) {
        let fade = rc_receiver_fade(rc_view.gi.zw, vd, radius) * rc_view.gi.y;
        var s = rc_value(vec4f(0.), 0.);
        if (fade > 0.0) {
            s = rc_upsample_pt(rc_gi, rc_gi_z, p, vd, w4.xyz / w4.w, n_up);
        }
        if (s.w > 0.0) {
            // Drive indirect diffuse from traced multi-bounce irradiance `s.v.rgb` plus
            // sky-occluded SH fill (no unoccluded `look.ambient` floor washing out deep
            // recesses), and preserve full-res 1080p contact AO for photorealistic grounding.
            let ga = textureLoad(rc_gb_a, p, 0);
            let gb = textureLoad(rc_gb_b, p, 0);
            let pt_compact = rc_view.misc.x > 2.5;
            let ga_rgb = select(ga.rgb, rc_decode_diffuse(ga, look.key.w), pt_compact);
            let gb_rgb = gb.rgb * select(1.0, 1.0 / 3.0, pt_compact);
            let env_i_pt = select(ga.a, textureLoad(rc_gb_d, p, 0).a * 4.0, pt_compact);
            let sky_vis = clamp(s.v.a, 0.0, 1.0);
            var e = s.v.rgb + rc_sh(n_up) * env_i_pt * (sky_vis * 0.65);
// sf:PATH_TRACE&UNDERWATER_GI_ATTEN+
            e = rc_underwater_gi_atten(rel + look.cam_pos.xyz, n_up, e, in_box);
// sf:PATH_TRACE&SURFACE_LIGHTING+
            broad = vec4f(e / LK_PI, s.w);
// sf:PATH_TRACE+
            let ao = rc_multi_bounce(mix(gb.a, 1.0, 0.15));
            let traced = gb_rgb * e * ao;
            add = fade * s.w * (traced - ga_rgb);
            dbg = traced;
            any_term = true;
            rt_gi_applied = true;
        }
    } else
// sf:end
    if (rc_view.misc.x > 0.5) {
        // At night (`look.sun.y < 0`) the static RT BVH carries no streetlamps/shop lights,
        // so ease RTGI blend down toward the rig's night ambient fill while keeping full daytime bounce.
// sf:!INTERIOR_PBR&!INTERIOR_VOLUMES_ALL+
        var day_gi = mix(0.28, 1.0, lk_smooth(-0.04, 0.08, look.sun.y));
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
        // Interior practicals are in the traced scene: their traced light stays whole at night.
        var day_gi = max(mix(0.28, 1.0, lk_smooth(-0.04, 0.08, look.sun.y)), in_box);
// sf:end
// sf:RADIANCE_CACHE+
        // World-space DDGI cache carries live `rt_local_lights` + neon/emissive multi-bounce day and night.
        if (rc_view.shadow_dbg.z > 0.5) {
            day_gi = 1.0;
        }
// sf:end
        let fade = rc_receiver_fade(rc_view.gi.zw, vd, radius) * rc_view.gi.y * day_gi;
        if (fade > 0.0) {
// sf:RT_REFINE-
        let s = rc_upsample(rc_gi, rc_gi_z, p, vd, true);
// sf:RT_REFINE+
        let s = rc_upsample(rc_gi, rc_gi_z, p, vd, n_up, true);
// sf:end
        if (s.w > 0.0) {
            let ga = textureLoad(rc_gb_a, p, 0);
            let gb = textureLoad(rc_gb_b, p, 0);
            let n = n_up;
            let sky_vis = clamp(s.v.a, 0.0, 1.0);
// sf:SURFACE_LIGHTING&!LIGHT_FIELD+
            // The unresolved sky remains hemispherical. The second depth channel
            // carries a direction estimate for traced incident radiance only.
            broad = vec4f((s.v.rgb * s.directional + rc_sh(n) * ga.a * sky_vis) / LK_PI, s.w);
// sf:SURFACE_LIGHTING&LIGHT_FIELD+
            // (`--light-field`) the sky is in the traced radiance too
            broad = vec4f(s.v.rgb * s.directional / LK_PI, s.w);
// sf:end
// sf:!INTERIOR_PBR&!INTERIOR_VOLUMES_ALL+
            let inside = 0.0;
            let amb_scale = 1.0;
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
            // Inside a sealed interior cut outdoor sky ambient so shelves, benches & niches stay rich.
            let inside = smoothstep(0.05, 0.35, in_box);
            var amb_scale = mix(1.0, mix(0.18, 0.85, sky_vis), inside);
// sf:HOUSE_CYCLES_PBR_ALL&INTERIOR_VOLUMES_ALL+
            // (`--house-cycles-pbr`) Tighten residual fake ambient floor in deep interior recesses
            // (down to 0.06) so room shading is sculpted by real traced GI bounce + contact AO.
            amb_scale = mix(1.0, mix(0.06, 0.55, sky_vis), inside);
// sf:end
// sf:DYNAMIC_LIGHTING&!LIGHT_FIELD|ENCLOSED_LIGHT&!LIGHT_FIELD|SOURCE_LIGHTING&!LIGHT_FIELD+
            // An opaque miss through the portal can see sky. A confirmed hit
            // in the room already carries any return from the rig or a lamp.
            let e = s.v.rgb + rc_sh(n) * ga.a * sky_vis;
// sf:LIGHT_FIELD+
            // (`--light-field`) the gathered irradiance alone: each escaping ray already took the
            // sky's radiance along it, so the sky arrives only through the openings the rays found.
            let e = s.v.rgb;
// sf:!RT_REFINE&!DYNAMIC_LIGHTING&!ENCLOSED_LIGHT&!SOURCE_LIGHTING&!LIGHT_FIELD+
            let e = s.v.rgb + look.ambient.xyz * amb_scale + rc_sh(n) * ga.a * mix(0.08 * (1.0 - inside), 1.0, sky_vis);
// sf:RT_REFINE&!DYNAMIC_LIGHTING&!ENCLOSED_LIGHT&!SOURCE_LIGHTING&!LIGHT_FIELD+
            // (`--rt-refine`) the sky floor in the traced shade outdoors, none inside sealed interiors.
            // When the 3-cascade DDGI radiance cache is live, `s.v.rgb` already carries true
            // multi-bounce indirect light at 1st-bounce hits: drop the 1-bounce synthetic sky
            // floor so alleys and underpasses are not double-counted or washed out.
            let rc_live = rc_view.shadow_dbg.z > 0.5;
            let day_out = smoothstep(0.02, 0.16, look.sun.y) * (1.0 - inside);
            let cool_sh = mix(vec3<f32>(1.0), mix(vec3<f32>(0.90, 0.97, 1.12), vec3<f32>(1.0), sky_vis), day_out);
            let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
            let hemi_floor = hemi * cool_sh * (select(0.24, 0.0, SF_PHOTOREAL || rc_live || TRUE_SOURCES) * (1.0 - sky_vis) * (1.0 - inside));
            let sh_floor = select(select(select(0.26, 0.08, SF_PHOTOREAL), 0.06, rc_live), 0.0, TRUE_SOURCES);
            let e = s.v.rgb + hemi_floor + look.ambient.xyz * amb_scale + rc_sh(n) * cool_sh * ga.a * mix(sh_floor * (1.0 - inside), 1.0, sky_vis);
// sf:end
// sf:!INTERIOR_PBR&!INTERIOR_VOLUMES_ALL&!LIGHT_FIELD+
            let ao = rc_multi_bounce(mix(gb.a, 1.0, 1.0 - rc_view.gi.x));
// sf:INTERIOR_PBR&!LIGHT_FIELD|INTERIOR_VOLUMES_ALL&!LIGHT_FIELD+
            // Near the eye (< 12 m) inside an interior volume preserve close-range contact occlusion.
            let ao = rc_multi_bounce(mix(gb.a, 1.0, 1.0 - max(rc_view.gi.x, mix(rc_view.gi.x, 0.78, inside * (1.0 - lk_smooth(2.5, 12.0, vd))))));
// sf:LIGHT_FIELD+
            // (`--light-field`) the rays already met the occluders: no screen occlusion or
            // multi-bounce guess on top (B keeps the material's own occlusion).
            let ao = 1.0;
// sf:end
            var e_eff = e;
// sf:LIGHT_FIELD&STABLE_INDIRECT+
            var room = false;
// sf:LIGHT_FIELD&STABLE_INDIRECT&INTERIOR_VOLUMES_ALL+
            room = in_box > .5;
// sf:LIGHT_FIELD&STABLE_INDIRECT+
            e_eff = rc_edge_irradiance(p, rel, n, gn.a, e, room);
// sf:LIGHT_FIELD&STABLE_INDIRECT&SURFACE_LIGHTING+
            // Rough reflections reuse this incident light. Keep the
            // directional response and avoid reintroducing the raw sample.
            if (room) { broad = vec4f(e_eff * s.directional / LK_PI, s.w); }
// sf:end
// sf:UNDERWATER_GI_ATTEN+
            e_eff = rc_underwater_gi_atten(rel + look.cam_pos.xyz, n, e_eff, in_box);
// sf:end
            let traced = gb.rgb * e_eff * ao;
            add = add + fade * (traced - ga.rgb);
            // gi:proof rc_contact_add(p, ao, fade, s.w);
            dbg = select(select(s.v.rgb, vec3<f32>(s.v.a), rc_view.misc.z < 2.5), traced, rc_view.misc.z < 1.5);
            any_term = true;
            rt_gi_applied = true;
        }
        }
    }
// sf:RADIANCE_CACHE+
    if (rc_view.shadow_dbg.z > 0.5 && ((!rt_gi_applied && rc_view.misc.x <= 1.5 && rc_view.misc.z <= 0.5) || rc_view.shadow_dbg.w > 0.5)) {
        let rc_dbg = rc_view.shadow_dbg.w;
        if (rc_dbg > 0.5) {
            let world_rc = rel + look.cam_pos.xyz;
            let v_rc = normalize(-rel + vec3<f32>(1e-6, 0.0, 0.0));
            let ddgi = rc_sample_irradiance(world_rc, n_up, v_rc);
            if (rc_dbg > 2.5) {
                dbg = vec3<f32>(ddgi.a);
            } else if (rc_dbg > 1.5) {
                let c0 = rc_eval_cascade(0u, world_rc, n_up, v_rc).a;
                let c1 = rc_eval_cascade(1u, world_rc, n_up, v_rc).a;
                let c2 = rc_eval_cascade(2u, world_rc, n_up, v_rc).a;
                dbg = vec3<f32>(c2 * (1.0 - max(c0, c1)), c0, c1 * (1.0 - c0));
            } else {
                dbg = ddgi.rgb;
            }
            any_term = true;
        } else {
            let dist_fade = rc_receiver_fade(vec2f(220., 320.), vd, radius);
            if (dist_fade > 0.001) {
                let gb = textureLoad(rc_gb_b, p, 0);
                let gb_rgb = gb.rgb * select(1.0, 1.0 / 3.0, rc_view.shadow_dbg.z > 1.5);
                if (max(gb_rgb.r, max(gb_rgb.g, gb_rgb.b)) > 1e-4) {
                    var ddgi: vec4<f32>;
                    if (rc_dbg < -0.5) {
                        // Half-resolution pre-evaluated DDGI irradiance (`rc_eval_half` bound in
                        // `rc_gi`/`rc_gi_z`) with normal+depth joint-bilateral upsample and exact
                        // full-res fallback on rejected 1-px silhouette edges.
// sf:CACHE_VISIBILITY+
                        let hs = rc_reconstruct_cache(p, rel, n_up, vd);
// sf:RADIANCE_CACHE&!CACHE_VISIBILITY+
                        let hs = rc_upsample_shadow(rc_gi, rc_gi_z, p, vd, n_up);
// sf:RADIANCE_CACHE+
                        if (hs.w > 0.0) {
                            ddgi = hs.v;
                        } else {
                            ddgi = rc_sample_irradiance(rel + look.cam_pos.xyz, n_up, normalize(-rel + vec3<f32>(1e-6, 0.0, 0.0)));
                        }
                    } else {
                        ddgi = rc_sample_irradiance(rel + look.cam_pos.xyz, n_up, normalize(-rel + vec3<f32>(1e-6, 0.0, 0.0)));
                    }
                    // (`--true-sources`) inside the probes' volume their answer stands, black
                    // too: the raster sky underneath would pass through walls. Only past
                    // the coarsest cascade's edge does the raster estimate come back.
                    var cover = 0.0;
                    if (TRUE_SOURCES && rc.origin_spacing[2].w > 0.0) {
                        let os = rc.origin_spacing[2];
                        let g = (rel + look.cam_pos.xyz - os.xyz) / os.w;
                        let top = vec3f(rc.dims_pad[2].xyz) - 1.0 - g;
                        cover = smoothstep(0.0, 1.0, min(min(min(g.x, g.y), g.z), min(min(top.x, top.y), top.z)));
                        // a probe not traced yet (just after a jump or a scroll) has refused nothing:
                        // the raster estimate holds until it answers
                        let dims = rc.dims_pad[2].xyz;
                        let cell = clamp(vec3i(round(g)), vec3i(0), vec3i(dims) - 1);
                        let slot = rc_toroidal_coord(cell + rc.scroll_offset[2].xyz, dims);
                        if (rc_probe_state[rc_probe_flat_idx(2u, slot)].published.w == 0.0) { cover = 0.0; }
                    }
                    let held = max(ddgi.a, cover);
                    if (held > 0.001) {
                        let ga = textureLoad(rc_gb_a, p, 0);
                        var ga_rgb = ga.rgb;
                        if (rc_view.shadow_dbg.z > 1.5) {
                            ga_rgb = rc_decode_diffuse(ga, look.key.w);
                        }
                        let ao_rc = rc_multi_bounce(mix(gb.a, 1.0, 0.35));
// sf:DYNAMIC_LIGHTING+
                        // The probe integral already includes escaping sky rays. Replace
                        // the raster estimate as confidence rises, including when black.
                        let ddgi_e = ddgi.rgb;
                        let blend_w = held * dist_fade;
// sf:RADIANCE_CACHE&!DYNAMIC_LIGHTING+
                        let inside_rc = smoothstep(0.05, 0.35, in_box);
                        var amb_scale = mix(1.0, 0.22, inside_rc);
// sf:RADIANCE_CACHE&!DYNAMIC_LIGHTING&HOUSE_CYCLES_PBR_ALL&INTERIOR_VOLUMES_ALL+
                        amb_scale = mix(1.0, 0.06, inside_rc);
// sf:RADIANCE_CACHE&!DYNAMIC_LIGHTING+
                        let ddgi_e = ddgi.rgb + look.ambient.xyz * amb_scale;
                        let blend_w = select(mix(0.65, 0.45, inside_rc) * ddgi.a, held, TRUE_SOURCES) * dist_fade;
// sf:RADIANCE_CACHE+
                        var ddgi_e_eff = ddgi_e;
// sf:RADIANCE_CACHE&UNDERWATER_GI_ATTEN+
                        ddgi_e_eff = rc_underwater_gi_atten(rel + look.cam_pos.xyz, n_up, ddgi_e_eff, in_box);
// sf:RADIANCE_CACHE&SURFACE_LIGHTING+
                        broad = vec4f(ddgi_e_eff / LK_PI, clamp(held * dist_fade, 0., 1.));
// sf:RADIANCE_CACHE+
                        let traced_rc = gb_rgb * ddgi_e_eff * ao_rc;
                        add = add + blend_w * (traced_rc - ga_rgb);
                        any_term = true;
                    }
                }
            }
        }
    }
// sf:end
    if (rc_view.misc.y > 0.5) {
        let fade = rc_receiver_fade(rc_view.refl.zw, vd, radius) * rc_view.refl.y;
        let is_glass = rc_view.refl.x > 0.5 && gn.a >= RC_GLASS_ALPHA;
        var rc_skip_refl = false;
// sf:PHYSICAL_MATERIALS+
        rc_skip_refl = !is_glass && all(textureLoad(rc_gb_d, p, 0).rgb == vec3f(0.));
// sf:INTERIOR_VOLUMES_ALL&!HOUSE_CYCLES_PBR_ALL&!PHYSICAL_MATERIALS+
        // Prevent half-res floor reflections from bleeding across perpendicular seams onto
        // vertical/sloped brushed stainless doors, portals & walls inside sky-sealed interiors.
        if (!is_person && !is_glass && in_box > 0.5 && n_up.y < 0.70) {
            rc_skip_refl = textureLoad(rc_gb_c, p, 0).a >= 0.10;
        }
// sf:INTERIOR_VOLUMES_ALL&HOUSE_CYCLES_PBR_ALL+
        // Prevent half-res floor reflections from bleeding onto rough vertical indoor walls,
        // while keeping smooth mirrors (`< 0.10`) and above-grade glazed ceramic/porcelain (`< 0.18`) traced.
        if (!is_person && !is_glass && in_box > 0.5 && n_up.y < 0.70) {
            let hc_r_lim = select(0.10, 0.18, (rel.y + look.cam_pos.y) >= 0.0);
            rc_skip_refl = textureLoad(rc_gb_c, p, 0).a >= hc_r_lim;
        }
// sf:INTERIOR_VOLUMES_ALL+
        // Let underground honed station floors (`SF_STATION_PATINA`, `world.y < 0.0`) keep
        // full-res textured SSR + local parallax corridor cubemap probes (`gc.rgb`) unless
        // `--hybrid-reflect` drives unified SSR-first + RT-fallback reflections directly.
        if (!is_person && !is_glass && !SF_HYBRID_REFLECT && SF_STATION_PATINA && in_iv > 0.5 && (rel.y + look.cam_pos.y) < 0.0) {
            rc_skip_refl = textureLoad(rc_gb_c, p, 0).a >= 0.10;
        }
// sf:end
        var s = rc_value(vec4<f32>(0.0), 0.0);
        var read_trace = fade > 0.0 && !rc_skip_refl;
// sf:SURFACE_LIGHTING+
        // At the fully broad end of the lobe the trace has exactly zero
        // weight. Keep the hemisphere replacement below and all debug views.
        if (read_trace && !is_glass && rc_view.misc.y > 1.0 && !debug_view) {
            read_trace = textureLoad(rc_gb_c, p, 0).a < max(1e-5, rc_view.misc.y - 1.);
        }
// sf:end
        if (read_trace) {
            if (is_glass) {
                let gv = textureLoad(rc_glass_refl, p, 0);
                s = rc_value(gv, select(0.0, 1.0, gv.a >= 0.0));
// sf:LAKE_REFLECTIONS+
            } else if (textureLoad(rc_gb_c, p, 0).a < 0.0) {
                s = rc_lake_reflection(p, w4.y / w4.w);
// sf:end
            } else {
// sf:RT_REFINE-
                s = rc_upsample(rc_refl, rc_refl_z, p, vd, false);
// sf:RT_REFINE+
                s = rc_upsample(rc_refl, rc_refl_z, p, vd, n_up, false);
// sf:end
            }
        }
// sf:SURFACE_LIGHTING+
        // At the cutoff replace the directional ray with the filtered hemisphere
        // where available. Otherwise retain the raster environment. Weight the
        // two contributions as a convex mix to avoid adding the same light twice.
        if (!is_glass && !rc_skip_refl && fade > 0. && broad.a > 0.) {
            let env = textureLoad(rc_gb_c, p, 0);
            let limit = rc_view.misc.y - 1.;
            if (limit > 0. && env.a >= max(0., limit - 0.10)) {
                let response = textureLoad(rc_gb_d, p, 0).rgb;
                let share = (1. - rc_ray_weight(env.a, limit)) * clamp(broad.a, 0., 1.);
                add += fade * share * (response * broad.rgb - env.rgb);
                any_term = true;
            }
        }
// sf:end
        if (fade > 0.0 && s.w > 0.0) {
            let gc = textureLoad(rc_gb_c, p, 0);
            var gd = textureLoad(rc_gb_d, p, 0);
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
            // D.gb on a lake hold the normal residual consumed by rr_trace.
            if (gc.a < 0.0) { gd = gd.rrra; }
// sf:end
// sf:!INTERIOR_PBR&!INTERIOR_VOLUMES_ALL+
            let traced = gd.rgb * s.v.rgb;
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
            // Honed marble/terrazzo floors inside sealed interiors keep a clear sealer coat Fresnel.
            let n_c = normalize(gn.xyz * 2.0 - 1.0);
            let floor_coat = select(smoothstep(0.05, 0.35, in_box) * smoothstep(0.80, 0.92, n_c.y) * (1.0 - smoothstep(0.11, 0.18, gc.a)), 0.0, is_person);
            var gd_eff = gd.rgb;
            if (floor_coat > 0.001) {
                let nv_c = clamp(dot(n_c, normalize(-rel)), 0.0, 1.0);
                let wax_f = 0.09 + 0.32 * pow(1.0 - nv_c, 3.2);
                gd_eff = mix(gd.rgb, max(gd.rgb, vec3<f32>(wax_f)), floor_coat);
            }
// sf:HOUSE_CYCLES_PBR_ALL&INTERIOR_VOLUMES_ALL+
            // (`--house-cycles-pbr`) Keep crisp glazed porcelain/tile Fresnel response on vertical/curved
            // indoor surfaces (`gc.a < 0.18`) while preserving full-strength silvered mirror RT reflections.
            let hc_in = smoothstep(0.05, 0.30, in_box);
            if (!is_person && !is_glass && hc_in > 0.001 && gc.a >= 0.0 && gc.a < 0.18) {
                let nv_hc = clamp(dot(n_c, normalize(-rel)), 0.0, 1.0);
                let hc_glaze_f = 0.04 + 0.96 * pow(1.0 - nv_hc, 5.0);
                let hc_glaze_w = hc_in * (1.0 - smoothstep(0.08, 0.18, gc.a)) * (1.0 - floor_coat);
                gd_eff = mix(gd_eff, max(gd_eff, vec3<f32>(hc_glaze_f)), hc_glaze_w * 0.65);
            }
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
            let traced = gd_eff * s.v.rgb;
// sf:end
            // `gc.rgb` carries only `indirect_s` (env IBL + SSR + glass coat) from `look_light.wgsl`
            // — never `local_lit` / `sky_cine_streaks` — so swapping `gc.rgb` for `traced` replaces
            // SSR cleanly without double-counting while leaving wet-asphalt GGX streaks 100% additive.
// sf:SURFACE_LIGHTING&!HOUSE_CYCLES_PBR_ALL+
            let limit = rc_view.misc.y - 1.;
            let trace_fraction = select(rc_ray_weight(gc.a, limit), 1., is_glass || gc.a < 0. || limit <= 0.);
            add += fade * trace_fraction * (traced - gc.rgb);
// sf:SURFACE_LIGHTING&HOUSE_CYCLES_PBR_ALL+
            let limit = rc_view.misc.y - 1.;
            let hc_mirror_full = !is_person && !is_glass && in_box > 0.05 && gc.a >= 0.0 && gc.a < 0.10;
            let trace_fraction = select(rc_ray_weight(gc.a, limit), 1., is_glass || gc.a < 0. || limit <= 0. || hc_mirror_full);
            add += fade * trace_fraction * (traced - gc.rgb);
// sf:SURFACE_LIGHTING-
            add = add + fade * (traced - gc.rgb);
// sf:end
            if (rc_view.misc.w > 0.5) {
                if (rc_view.misc.w > 5.5) {
                    dbg = vec3<f32>(clamp(s.v.a / 50.0, 0.0, 1.0), clamp(s.v.a / 5.0, 0.0, 1.0), select(0.0, 1.0, s.v.a >= 0.0 && s.v.a < 1.0));
                } else if (rc_view.misc.w > 4.5) {
                    dbg = gn.xyz;
                } else if (rc_view.misc.w > 3.5) {
                    dbg = vec3<f32>(select(0.0, 1.0, is_glass), gn.a, s.w);
                } else {
                    dbg = select(select(gc.rgb, s.v.rgb, rc_view.misc.w < 2.5), traced, rc_view.misc.w < 1.5);
                }
            }
            any_term = true;
        }
    }
    if (rc_view.shadow.x > 0.5) {
        let fade = rc_receiver_fade(rc_view.shadow.zw, vd, radius) * rc_view.shadow.y;
// sf:INTERIOR_DAYLIGHT+
        if (in_box > .5 && fade > 0. && !debug_view && look.sun.y > 0. &&
            textureDimensions(rc_shadow).x == textureDimensions(rc_gb_n).x) {
            add += fade * rc_room_shaft(p, vd, normalize(rel));
        }
// sf:end
        let gk = textureLoad(rc_gb_k, p, 0);
        var s = rc_value(vec4f(0.), 0.);
        if (fade > 0.0 && (debug_view || any(gk.rgb > vec3f(0.)))) {
            s = rc_upsample_shadow(rc_shadow, rc_shadow_z, p, vd, n_up);
        }
        if (s.w > 0.0) {
            let vis_raw = clamp(s.v.r, 0.0, 1.0);
            let vis_rt_opaque = mix(1.0, vis_raw, clamp(look.key_dir.w, 0.0, 1.0));
            let vis_csm = clamp(gk.a, 0.0, 1.0);
            // With --rt-map-hold this channel also prevents positive sun lifts from
            // mixed distant and contact blockers on mapped city receivers. It does
            // not weaken traced contact occlusion or hand regional light to city maps.
            // Where the primary shadow ray crossed a coarse tree-canopy proxy (`s.v.a > 0`: a
            // crown traced without its leaf cards, rt_leaf.rs; a carded crown's leaves are in
            // `vis_raw` itself), preserve CSM's crisp alpha-tested lacy leaf shadows while keeping
            // all opaque RT shadows (tree trunks, poles, cars, pedestrians, buildings) via `min`.
            let fol_w = smoothstep(0.05, 0.35, s.v.a);
            var vis_rt = mix(vis_rt_opaque, min(vis_rt_opaque, vis_csm), fol_w);
// sf:FAR_SHADE_BY_RAY-
            // Agents and props (`CityPart::Rest`) read CSM cascades (`LK_SHADOW_FAR = false`),
            // so defer distant (> 85..130 m) opaque RT blockers back to `vis_csm` across all
            // quality tiers; all street-scale RT shadows (0..85 m: tires, walkers, hydrants,
            // poles, signs, trunks, canyon facades) stay 100% hardware RT while far-LOD
            // skyscrapers never darken ground beneath sunlit pedestrians and vehicles.
            // A regional cut carries its own casters. There is no city
            // cascade to take over a distant opaque hit in this frame.
            if (!lk_regional_view() && vis_raw < 0.995 && s.v.g < rc_view.shadow_dbg.y * 0.95) {
                let long_w = smoothstep(85.0, 130.0, s.v.g);
                vis_rt = mix(vis_rt, vis_csm, long_w);
            }
// sf:SHADE_FIX+
            // (`--shade-fix`, shade_fix.rs) the traced pass only adds shadow: it never lights a texel
            // the raster map has in shade, since a crown missing from the traced scene (or larger than
            // its stand-in) would otherwise lose its leaf shadow to full sun.
            vis_rt = min(vis_rt, vis_csm);
// sf:end
            let sun_unshad = max(gk.rgb, vec3<f32>(0.0));
            add = add + fade * sun_unshad * (vis_rt - vis_csm);
            if (rc_view.shadow_dbg.x > 0.5) {
                if (rc_view.shadow_dbg.x > 3.5) {
                    dbg = vec3<f32>(clamp(s.v.g / 60.0, 0.0, 1.0), clamp(s.v.g / 6.0, 0.0, 1.0), select(0.0, 1.0, s.v.g < 1.5));
                } else if (rc_view.shadow_dbg.x > 2.5) {
                    dbg = vec3<f32>(clamp(0.5 + 0.5 * (vis_rt - vis_csm), 0.0, 1.0));
                } else if (rc_view.shadow_dbg.x > 1.5) {
                    dbg = vec3<f32>(vis_csm);
                } else {
                    dbg = vec3<f32>(vis_rt);
                }
            }
            any_term = true;
        }
    }
// sf:PT_RESTIR_DI+
    if (rc_view.di.x > 0.5) {
        let di_fade = (1.0 - lk_smooth(rc_view.di.z, rc_view.di.w, vd)) * rc_view.di.y;
        if (di_fade > 0.0) {
            let p0_di = w4.xyz / w4.w;
            let s_di = rc_upsample_pt(rc_di, rc_di_z, p, vd, p0_di, n_up);
            if (s_di.w > 0.0) {
                // Direct clustered local lights were skipped inside `look_light.wgsl` across
                // PT ReSTIR DI's coverage (smoothly cross-faded 140..200 m), so composite is pure additive.
                add = add + di_fade * s_di.v.rgb;
                any_term = true;
            }
        }
    }
// sf:end
// sf:RESTIR_DI+
    // di:proof if (rc_counts.mode != 0u && gn.a >= RC_GLASS_ALPHA) {
    // di:proof     atomicAdd(&rc_counts.glass, 1u);
    // di:proof     if (rc_view.restir.x > 0.5) { rc_save_receiver(p, d, gn, vec4f(0.), 41u, vec3f(0.), vec3f(0.), vec3f(0.)); }
    // di:proof }
    var sample_di = rc_view.restir.x > 0.5 && gn.a < RC_GLASS_ALPHA;
    if (sample_di && !debug_view) {
        sample_di = rc_view.restir.y != 0.;
    }
    var edge_gain = vec3f(0.);
    if (sample_di) {
        let rdi_s = rc_upsample_restir(p, vd, n_up);
        let gb_rdi = textureLoad(rc_gb_b, p, 0);
        // `gb_rdi.rgb` carries `albedo / PI * diffuse_share * s.ao * rg_keep`.
        // Keep the stored texel for the proof. Decode compact RGB before
        // multiplication so Metal applies the factor of three only to B.
        let gb_rdi_rgb = select(gb_rdi.rgb, gb_rdi.rgb * (1.0 / 3.0), rc_view.restir.x > 1.5);
        let ao_rdi = rc_multi_bounce(mix(gb_rdi.a, 1.0, 0.35));
        let gain_rdi = gb_rdi_rgb * ao_rdi * rc_view.restir.y;
        if (rdi_s.w > 0.0) {
            let incident_rdi = max(rdi_s.v.rgb, vec3f(0.));
            let direct_rgb = incident_rdi * gain_rdi;
            add = add + direct_rgb;
            // di:proof if (rc_counts.mode != 0u) { rc_count_di(p, d, gn, gb_rdi, true, direct_rgb, incident_rdi, gain_rdi); }
            // A matched shadow owns the sample but needs no additive colour write.
            any_term = any_term || debug_view || any(incident_rdi > vec3f(0.));
        } else {
            edge_gain = gain_rdi;
            // di:proof if (rc_counts.mode != 0u) { rc_count_di(p, d, gn, gb_rdi, false, vec3f(0.), vec3f(0.), vec3f(0.)); }
        }
    }
// sf:end
// sf:RESTIR_DI&!PT_RESTIR_DI+
    // Only an unsupported receiver may read its own fresh visibility result.
    // The top-left half grid belongs to the filter. In an odd viewport the
    // final even column or row has no anchor and uses the adjacent spare slot.
    if (any(edge_gain > vec3f(0.)) && d > 0. && vd > 0.) {
        let fd = vec2i(rc_view.size.zw);
        let hd = vec2i(rc_view.size.xy);
        let slot = p / 2 + (p % vec2i(2)) * ((fd + 1) / 2);
        if (any(slot >= hd) && all(textureDimensions(rc_restir_di) >= vec2u(fd))) {
            let edge = textureLoad(rc_restir_di, slot, 0);
            if (edge.a == 1.) {
                let recovered = max(edge.rgb, vec3f(0.)) * edge_gain;
                add = add + recovered;
                any_term = any_term || debug_view || any(recovered > vec3f(0.));
                // di:proof if (rc_counts.mode != 0u) { rc_count_edge(p, recovered); }
            }
        }
    }
// sf:end
    if (!any_term) {
        discard;
    }
    var out: RcOut;
    if (debug_view) {
        // the debug views (the replacing pipeline).
        out.color = vec4<f32>(dbg, 1.0);
        return out;
    }
    // added to the colour (one + one): the traced light in place of the rig's.
    out.color = vec4<f32>(add, 0.0);
    return out;
}
