// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// Radiosity/LumenRadiosity.ush:88–92,145–190,203–216,244–281.
// LumenRadiosityHardwareRayTracing.usf:71–145 and LumenRadiosity.usf:
// 164–170,326–373,394–450,465–567. SHCommon.ush:222–230,276–289.
// MonteCarlo.ush:28–46,66–71,235–250. LumenSurfaceCache.ush:51–64.
// RandomPCG.ush:34–66. The non-blue-noise branch uses a fixed jitter
// index. A workgroup filters one card in shared memory. The last complete
// outgoing bank supplies the next diffuse bounce only when the full input
// comparison succeeds. Never mix invalidated history into a new solve.
const RT_PASS_GI: bool = true;
// lr:tap-begin
const LR_STRIDE = 4u;
const LR_TEXELS = 76800u;
const LR_GRID = 4u;

// Tile coordinates are local to a page. The fixed index repeats across
// frames so that all prior incoming sources can be compared on the same ray.
fn lr_hammersley(seed: vec2u) -> vec2f {
    let phase = lc.jitter.x % 4u;
    let x = fract(f32(phase) * .25 + f32(seed.x) / 65536.);
    let y = f32((reverseBits(phase) >> 16u) ^ seed.y) / 65536.;
    return vec2f(x,y);
}
fn lr_probe_texel(q: vec2u) -> vec2u {
    let offset = lr_hammersley(vec2u(0x4ae4u,0x9bdbu));
    return q * LR_STRIDE + vec2u(offset * f32(LR_STRIDE));
}
// lr:tap-end
fn lr_texel_center(probe: vec2u) -> vec2f {
    if (lc.jitter.y != 0u) { return vec2f(.5); }
    var state = vec3u(probe,0u) * 1664525u + vec3u(1013904223u);
    for (var i=0u; i<2u; i++) {
        state.x += state.y * state.z;
        state.y += state.z * state.x;
        state.z += state.x * state.y;
    }
    return lr_hammersley(state.xy >> vec2u(16u));
}
fn lr_probe_id(face: u32, coord: vec2u) -> u32 {
    return (face * LR_GRID + coord.y) * LR_GRID + coord.x;
}
fn lr_normal(t: LcTexel) -> vec3f {
    return lc_decode_normal(t.face.x);
}
fn lr_position(face: u32, xy: vec2u, depth: f32) -> vec3f {
    let page = lc_page(face);
    let f = page.slot_face >> 16u;
    let uv = (vec2f(xy) + .5) * (2. / f32(LC_WIDTH)) - 1.;
    let z = (1. - depth * 2.) * select(-1., 1., (f & 1u) != 0u);
    let p = vec3f(uv,z);
    var xyz = p;
    if (f / 2u == 0u) { xyz = p.zxy; }
    if (f / 2u == 1u) { xyz = p.yzx; }
    return page.center.xyz + xyz * page.extent.xyz;
}
fn lr_direction(n: vec3f, coord: vec2u, center: vec2f) -> vec3f {
    let uv = (vec2f(coord) + center) / 4.;
    let phi = 2. * LK_PI * uv.x;
    let st = sqrt(1. - uv.y * uv.y);
    let local = vec3f(st * cos(phi), st * sin(phi), uv.y);
    var tx = vec3f(0.,-1.,0.);
    var ty = vec3f(-1.,0.,0.);
    if (n.z >= -.9999999) {
        let a = 1. / (1. + n.z);
        let b = -n.x * n.y * a;
        tx = vec3f(1. - n.x * n.x * a,b,-n.x);
        ty = vec3f(b,1. - n.y * n.y * a,-n.y);
    }
    return mat3x3f(tx,ty,n) * local;
}
fn lr_basis(n: vec3f) -> vec4f {
    return vec4f(.282095, -.488603*n.y, .488603*n.z, -.488603*n.x);
}
fn lr_project(sh: LrSH, d: vec3f, radiance: vec3f) -> LrSH {
    let basis = lr_basis(d) * (2. * LK_PI / 16.);
    return LrSH(sh.red+basis*radiance.r,sh.green+basis*radiance.g,sh.blue+basis*radiance.b);
}
fn lr_irradiance(sh: LrSH, n: vec3f) -> vec3f {
    let transfer = lr_basis(n) * vec4f(LK_PI,vec3f(2. * LK_PI / 3.));
    return max(vec3f(0.), vec3f(dot(transfer,sh.red),dot(transfer,sh.green),dot(transfer,sh.blue)));
}
fn lr_bounce(sh:LrSH, n:vec3f, albedo:vec3f) -> vec3f {
    return lr_irradiance(sh,n) * (albedo/LK_PI);
}
fn lr_limit(radiance:vec3f) -> vec3f {
    let peak = max(radiance.x,max(radiance.y,radiance.z));
    let limit = 40. / max(look.key.w, .0001);
    if (peak > limit) {return radiance * (limit/peak);}
    return radiance;
}

// Hardware hits fetch outgoing direct light and the previous indirect
// independently. A wrong owner, primitive, invalid depth or unsupported
// material takes the ordinary lighting path for this ray only.
fn lr_hit_light(h: RtHit, o: vec3f, d: vec3f, reach: f32) -> vec3f {
// sf:RT_REFINE-
    return rt_hit_light(h,o,d,0.,reach);
// sf:RT_REFINE&!SURFACE_LIGHTING+
    return rt_hit_light(h,o,d,0.,reach,.55);
// sf:RT_REFINE&SURFACE_LIGHTING+
    return rt_hit_light(h,o,d,0.,reach,1.);
// sf:end
}

@compute @workgroup_size(8,8,1)
fn lr_trace(@builtin(global_invocation_id) id: vec3u) {
    let coord = lr_probe_texel(id.xy / 4u);
    let t = lc.texels[lc_texel(id.z,coord)];
    let dst = lc_texel(id.z,id.xy);
    var value: LrRay;
    if (t.lit_depth.w >= 0.) {
        lc_observe(11u);
        let n = lr_normal(t);
        let o = lr_position(id.z,coord,t.lit_depth.w) + n * .001;
        let d = lr_direction(n,id.xy % 4u,lr_texel_center(id.xy / 4u));
        let reach = bitcast<f32>(lc.settings.w);
        let h = rt_hit(o,d,.001,reach);
        if (h.hit) {
            var prior = vec3f(0.);
            let hit = lc_projected(h,o + h.t * d,0.,reach,&prior);
            if (hit.a > 0.) {
                lc_observe(12u);
                value.source = vec4f(hit.rgb,1.);
                value.prior = vec4f(prior,1.);
            } else {
                value.source = vec4f(lr_hit_light(h,o,d,reach),2.);
            }
        } else {
            lc_observe(13u);
            value.source = vec4f(max(rt_open_radiance(d),vec3f(0.)),3.);
        }
    }
    if (any(value.source != lc.rays[dst].source)) {
        atomicOr(&lc.changed,4u);
        atomicOr(&lc.page_changes[id.z],4u);
    }
    lc.rays[dst] = value;
}

// Each 4x4 workgroup owns one card. Reuse neighboring SH coefficients
// only across the same primitive and tangent plane. Keep the previous
// bounce out of the temporal estimate, including after a page remap.
struct LrPair { direct: LrSH, total: LrSH }
var<workgroup> lr_page: array<LrPair,16>;
fn lr_add(a:LrSH, b:LrSH, weight:f32) -> LrSH {
    return LrSH(a.red+b.red*weight,a.green+b.green*weight,a.blue+b.blue*weight);
}
fn lr_mean(a:LrSH, weight:f32) -> LrSH {
    return LrSH(a.red/weight,a.green/weight,a.blue/weight);
}
// Store the bypass share in the upper half so the original zeroed
// directory and an unedited settings layer retain full filtering.
fn lr_strength() -> f32 {
    return 1. - f32(lc.settings.z >> 16u) / 65535.;
}
fn lr_filter(face: u32, key: vec2u, t: LcTexel) -> LrPair {
    let slot = key.y * LR_GRID + key.x;
    var result = lr_page[slot];
    let strength = lr_strength();
    if (t.lit_depth.w < 0. || strength == 0.) { return result; }
    let n = lr_normal(t);
    let p = lr_position(face,lr_probe_texel(key),t.lit_depth.w);
    var weight = 1.;
    let offsets = array<vec2i,4>(vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1));
    for (var i = 0u; i < 4u; i++) {
        let other = vec2i(key) + offsets[i];
        if (any(other < vec2i(0)) || any(other >= vec2i(i32(LR_GRID)))) {continue;}
        let neighbor = vec2u(other);
        let coord = lr_probe_texel(neighbor);
        let q = lc.texels[lc_texel(face,coord)];
        if (q.lit_depth.w < 0. || q.geometry != t.geometry || any(q.face.yzw != t.face.yzw)) {continue;}
        let cosine = dot(n,lr_normal(q));
        if (cosine <= 0. || !lr_plane_weight(p,n,lr_position(face,coord,q.lit_depth.w))) {continue;}
        let w = .5 * cosine * cosine * strength;
        let tap = lr_page[neighbor.y * LR_GRID + neighbor.x];
        result.direct = lr_add(result.direct,tap.direct,w);
        result.total = lr_add(result.total,tap.total,w);
        weight += w;
    }
    return LrPair(lr_mean(result.direct,weight),lr_mean(result.total,weight));
}

// All rays and the complete atlas comparison finish before a single value
// from the previous bank is allowed to influence any surface.
@compute @workgroup_size(4,4,1)
fn lr_convert(@builtin(global_invocation_id) id: vec3u) {
    let coord = lr_probe_texel(id.xy);
    let t = lc.texels[lc_texel(id.z,coord)];
    let fresh = atomicLoad(&lc.changed) == 0u;
    let probe = lr_probe_id(id.z,id.xy);
    var estimate: LrPair;
    var decision = 0u;
    if (t.lit_depth.w >= 0.) {
        let n = lr_normal(t);
        let center = lr_texel_center(id.xy);
        for (var i = 0u; i < 16u; i++) {
            let sample_at = vec2u(i % 4u, i / 4u);
            let ray = lc.rays[lc_texel(id.z,id.xy*4u + sample_at)];
            let radiance = ray.source.xyz + select(vec3f(0.),ray.prior.xyz,fresh);
            let d = lr_direction(n,sample_at,center);
            estimate.direct = lr_project(estimate.direct,d,lr_limit(ray.source.xyz));
            estimate.total = lr_project(estimate.total,d,lr_limit(radiance));
        }
        let page = lc.pages[id.z];
        let mode = lc.settings.z & 3u;
        let retained = mode==2u || (mode==1u && (page.slot_face & 256u)!=0u);
        // A mask in the primary (bit 9) or bounce (bit 10) volume
        // can change without a new geometry publication.
        let stable = retained && (page.slot_face & 1536u)==0u && lc.meshes[page.slot_face & 255u].owner.z==0u;
        let change = atomicLoad(&lc.page_changes[id.z]);
        decision = 105u;
        if (stable && lr_strength() > 0. && (lc.settings.z & 8u) == 0u) {
            decision = select(107u,106u,(change & 2u)!=0u);
            if (change==0u) {
                // Feed one previous spatial estimate back into the same
                // surface stencil. A distant change cannot resurrect its
                // bounced light here: only first-bounce samples persist.
                decision = 104u;
                let old = lc.direct_history[probe];
                let delta = lr_add(old,estimate.direct,-1.);
                estimate.direct = lr_add(estimate.direct,delta,.5 * lr_strength());
                estimate.total = lr_add(estimate.total,delta,.5 * lr_strength());
            }
        }
        if (lc.settings.y != 0u) { atomicAdd(&lc.counts[decision],1u); }
    }
    if (lc.settings.y != 0u && all(id.xy == vec2u(2u))) {
        let start = 5u * id.z;
        lc.sampled_probe[start] = vec4u(lc.pages[id.z].slot_face,t.geometry,decision,atomicLoad(&lc.page_changes[id.z]));
        // On a miss the capture already recorded the rejection for this ray.
        if (decision != 0u) { lc.sampled_probe[start+1u] = t.face; }
        lc.sampled_probe[start+2u] = bitcast<vec4u>(t.lit_depth);
    }
    lr_page[id.y * LR_GRID + id.x] = estimate;
    workgroupBarrier();
    let filtered = lr_filter(id.z,id.xy,t);
    lc.direct_history[probe] = filtered.direct;
    lc.sh[probe] = filtered.total;
    if (all(id == vec3u(0u)) && lc.settings.y != 0u) {
        atomicStore(&lc.counts[15u],atomicLoad(&lc.changed));
    }
}

fn lr_plane_weight(p: vec3f,n: vec3f,q: vec3f) -> bool {
    let relative = max(abs(dot(p-q,n))/(length(q-p)+.0001),.1);
    return exp2(-100. * relative * relative) > .01;
}
@compute @workgroup_size(8,8,1)
fn lr_integrate(@builtin(global_invocation_id) id: vec3u) {
    let texel = lc_texel(id.z,id.xy);
    let dst = lc.bank * LR_TEXELS + texel;
    let t = lc.texels[texel];
    var result = vec4f(0.);
    var p = vec3f(0.);
    if (t.lit_depth.w >= 0.) {
        p = lr_position(id.z,id.xy,t.lit_depth.w);
        let n = lr_normal(t);
        let x = vec2u(max(vec2i(id.xy) - vec2i(lr_probe_texel(vec2u(0u))),vec2i(0)));
        let start = x / LR_STRIDE;
        let f = (vec2f(x - start * LR_STRIDE) + 1.) / (f32(LR_STRIDE)+2.);
        var sh: LrSH;
        var total = 0.;
        for (var tap = 0u; tap < 4u; tap++) {
            let offset = vec2u(tap & 1u,tap >> 1u);
            let key = start + offset;
            if (any(key >= vec2u(LR_GRID))) {continue;}
            let coord = lr_probe_texel(key);
            let q = lc.texels[lc_texel(id.z,coord)];
            if (q.lit_depth.w < 0. || t.geometry != q.geometry ||
                any(t.face.yzw != q.face.yzw) || dot(n,lr_normal(q)) <= 0.) {continue;}
            if (!lr_plane_weight(p,n,lr_position(id.z,coord,q.lit_depth.w))) {continue;}
            let weight = select(1.-f, f, offset != vec2u(0u));
            let w = weight.x * weight.y;
            let incoming = lc.sh[lr_probe_id(id.z,key)];
            sh.red += w*incoming.red;
            sh.green += w*incoming.green;
            sh.blue += w*incoming.blue;
            total += w;
        }
        if (total > 0.) {
            let albedo = vec3f(unpack2x16float(t.material.x),unpack2x16float(t.material.y).x);
            result = vec4f(lr_bounce(sh,n,clamp(albedo,vec3f(0.),vec3f(1.)))/total,1.);
            lc_observe(14u);
        }
    }
    // Clear invalidated texels too, so neither face can retain stale energy.
    lc.indirect[dst] = result;
    if (lc.settings.y != 0u && all(id.xy == lr_probe_texel(vec2u(2u)))) {
        let start = 5u * id.z;
        lc.sampled_probe[start+3u] = bitcast<vec4u>(vec4f(p,1.));
        lc.sampled_probe[start+4u] = bitcast<vec4u>(result);
    }
}
