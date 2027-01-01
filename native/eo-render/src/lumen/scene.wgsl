// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// LumenSurfaceCacheSampling.ush 99–181, 229–320, 436–524, 572–586.
// Earth chains independently captured local pages per signed direction.
// Keep matching static intersections resident. Never reuse light across frames.

struct LcMesh {
    center: vec4f,
    extent: vec4f,
    owner: vec4u, // TLAS slot + 1, custom data, dynamic kind and model
};
struct LcPage {
    center: vec3f, slot_face: u32,
    extent: vec3f, next: u32,
};

struct LcTexel {
    lit_depth: vec4f, // direct illumination and emissive, normalized depth
    sky: vec3f, geometry: u32,
    material: vec4u, // half-float albedo, roughness, emission and metalness
    face: vec4u, // oct normal, material ID, primitive and material flags
};
struct LcAtlas {
    counts: array<atomic<u32>, 160>,
    settings: vec4u, // mesh count, observing, visibility reuse mode, reach
    mesh_for_instance: array<u32, 8192>,
    meshes: array<LcMesh, 50>,
    heads: array<u32, 300>,
    pages: array<LcPage, 300>,
    texels: array<LcTexel>,
    // lc:records
};
@group(0) @binding(21) var<storage,read_write> lc: LcAtlas;
const LC_WIDTH = 16u;
const LC_GROVE_BLADES = 0xffffffffu;
// LumenHardwareRayTracingCommon.cpp 164–168, centimetres to metres.
const LC_BIAS = .10;
fn lc_observe(i: u32) {
    if (lc.settings.y != 0u) { atomicAdd(&lc.counts[i], 1u); }
}
fn lc_texel(face: u32, coord: vec2u) -> u32 {
    return (face * LC_WIDTH + coord.y) * LC_WIDTH + coord.x;
}
// Earth keeps the original material ID at the hit after the model/kit
// offset is applied. Octahedral normals leave one full lane for this ID.
fn lc_encode_normal(n: vec3f) -> u32 {
    var uv = n.xy / max(dot(abs(n),vec3f(1.)),1e-20);
    if(n.z < 0.) { uv = (1.-abs(uv.yx))*select(vec2f(-1.),vec2f(1.),uv>=vec2f(0.)); }
    return pack2x16snorm(uv);
}
fn lc_decode_normal(word:u32) -> vec3f {
    let xy=unpack2x16snorm(word);
    let z=1.-abs(xy.x)-abs(xy.y);
    return normalize(vec3f(xy-select(vec2f(-1.),vec2f(1.),xy>=vec2f(0.))*max(0.,-z),z));
}

fn lc_finish(hit: RtHit) -> vec2f {
// sf:SURFACE_LIGHTING+
    return vec2f(hit.rough, hit.metal);
// sf:SURFACE_LIGHTING-
    return hit.card_finish;
// sf:end
}
// Read exactly the first vertex tag that rt_hit used for this primitive.
fn lc_prop_blade(h: RtHit, geometry_base: u32) -> bool {
    let gb = RT_DYN_GEO_BASE_W + (geometry_base + h.card.z) * RT_DYN_GEO_WORDS;
    let at = RT_DYN_IDX_BASE_W + rt_dyn[gb+1u] + h.card.w*3u;
    let v = rt_dyn[gb] + rt_dyn[at];
    return (rt_dyn[RT_DYN_VERT_BASE_W + v*5u + 4u] >> 24u) == RT_DYN_VTAG_BLADE;
}
fn lc_selectable(hit: RtHit) -> bool {
    if (!hit.hit || hit.card.x == 0u || hit.card.x > 8192u) { return false; }
    // The dedicated moving directory entry is the paired scene BLAS.
    // Neither closed canopies nor shadow-only twins can qualify as blades.
    if ((hit.card.y & RT_DYN_BIT) != 0u) {
        if ((hit.card.y & RT_LEAF_BIT) != 0u) { return false; }
        let slot = lc.mesh_for_instance[hit.card.x - 1u];
        if (slot != 0u && slot <= lc.settings.x) {
            let owner = lc.meshes[slot - 1u].owner;
            if (owner.z == LC_GROVE_BLADES) {
                let ib = (hit.card.y & 0x7fffffu) * RT_DYN_INST_WORDS;
                if (any(owner.xy != hit.card.xy) || rt_dyn[ib+5u] != RT_DYN_KIND_PROP ||
                    !lc_prop_blade(hit, rt_dyn[ib+4u])) { return false; }
            }
        }
    }
    if ((hit.flags & RT_HF_PERSON) != 0u) {
        let slot = lc.mesh_for_instance[hit.card.x - 1u];
        if (slot == 0u || slot > lc.settings.x) { return false; }
        let owner = lc.meshes[slot - 1u].owner;
        if (owner.z != RT_DYN_KIND_PERSON || any(owner.xy != hit.card.xy)) { return false; }
    }
    return lc_finish(hit).y == 0.
        && (hit.flags & (RT_F_GLASS | RT_HF_WATER | RT_HF_FOLIAGE | RT_HF_BACKFACE | RT_HF_CAR_PAINT)) == 0u;
}
// Separate shadow-only leaf twins (never in these rays) from actual
// canopy hits and geometric blade hits, including current grove poses.
fn lc_receiver(h: RtHit) -> u32 {
    if (!h.hit || h.card.x == 0u) { return 5u; }
    if ((h.card.y & RT_DYN_BIT) == 0u) { return 0u; }
    if ((h.card.y & RT_LEAF_BIT) != 0u) { return 5u; }
    if ((h.flags & RT_HF_FOLIAGE) != 0u) { return 3u; }
    let ib = (h.card.y & 0x7fffffu) * RT_DYN_INST_WORDS;
    let base = rt_dyn[ib + 4u];
    let kind = rt_dyn[ib + 5u];
    if (kind == RT_DYN_KIND_PERSON) { return select(4u,2u,base >= LC_SKIN_FIRST); }
    let gb = RT_DYN_GEO_BASE_W + (base + h.card.z) * RT_DYN_GEO_WORDS;
    if (rt_is_fig_blade(kind, rt_dyn[gb+2u])) { return 3u; }
    if (kind == RT_DYN_KIND_PROP && lc_prop_blade(h, base)) { return 3u; }
    return 1u;
}
fn lc_coverage(h: RtHit, column: u32) {
    if (lc.settings.y != 0u && !LC_RADIOSITY_TRACE) {
        atomicAdd(&lc.counts[80u + 3u*lc_receiver(h) + column],1u);
        // lc:model-proof
    }
}
// Faces share coordinates with their orthographic capture. +X projects
// onto YZ, +Y onto ZX, +Z onto XY. Each opposite face reverses depth.
fn lc_axis(p: vec3f, i: u32) -> vec3f {
    if (i == 0u) { return p.yzx; }
    if (i == 1u) { return p.zxy; }
    return p;
}
// Decode the same signed-world order as rt_skin. A dynamic card follows
// the current posed cut. Missing or unusable spans keep the root envelope
// and ordinary hit-lighting fallback, never another slot's projection.
fn lc_world_coord(ordered: u32) -> f32 {
    return bitcast<f32>(ordered ^ select(0xffffffffu, 0x80000000u, (ordered >> 31u) != 0u));
}
fn lc_pose(mesh: LcMesh) -> LcMesh {
    if (mesh.owner.z != RT_DYN_KIND_PERSON || mesh.center.w == 0. ||
        (mesh.owner.y & RT_DYN_BIT) == 0u) { return mesh; }
    let ib = (mesh.owner.y & 0x7fffffu) * RT_DYN_INST_WORDS;
    if (ib >= RT_DYN_GEO_BASE_W || rt_dyn[ib+5u] != RT_DYN_KIND_PERSON) { return mesh; }
    let geo = rt_dyn[ib+4u];
    if (geo < LC_SKIN_FIRST || geo >= LC_SKIN_FIRST + 32u) { return mesh; }
    let at = rt_dyn[RT_DYN_GEO_BASE_W + geo * RT_DYN_GEO_WORDS + 3u];
    if (at != LC_SKIN_SPANS + (geo - LC_SKIN_FIRST) * 8u || at + 7u >= arrayLength(&rt_dyn)) {
        return mesh;
    }
    if (rt_dyn[at+6u] != 0u || f32(rt_dyn[at+7u]) != mesh.center.w) { return mesh; }
    var lo: vec3f;
    var hi: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        lo[axis] = lc_world_coord(~rt_dyn[at+axis]);
        hi[axis] = lc_world_coord(rt_dyn[at+3u+axis]);
    }
    if (!all(lo <= hi)) { return mesh; }
    return LcMesh(vec4f(lo * .5 + hi * .5, mesh.center.w),
        vec4f(max(hi * .5 - lo * .5, vec3f(.01)), 0.), mesh.owner);
}
fn lc_projection(raw: LcPage, mesh: LcMesh) -> LcPage {
    if (mesh.owner.z == RT_DYN_KIND_PERSON && mesh.center.w != 0.) {
        return LcPage(mesh.center.xyz, raw.slot_face, mesh.extent.xyz, raw.next);
    }
    return raw;
}
fn lc_page(face: u32) -> LcPage {
    let raw = lc.pages[face];
    return lc_projection(raw, lc_pose(lc.meshes[raw.slot_face & 255u]));
}

fn lc_surface(h: RtHit, pos: vec3f, sky: f32, reach: f32) -> vec4f {
    lc_observe(4u);
    lc_coverage(h, 1u);
    if (!lc_selectable(h) || reach != bitcast<f32>(lc.settings.w)) {
        lc_observe(5u);
        return vec4f(0.);
    }
    let slot = lc.mesh_for_instance[h.card.x - 1u];
    if (slot == 0u || slot > lc.settings.x) {
        lc_observe(6u);
        return vec4f(0.);
    }
    let m = lc_pose(lc.meshes[slot - 1u]);
    let local = pos - m.center.xyz;
    if (any(m.owner.xy != h.card.xy) || any(abs(local) > m.extent.xyz + .5 * LC_BIAS)) {
        lc_observe(7u);
        return vec4f(0.);
    }
    let axis_weights = h.n * h.n;
    var sum = vec4f(0.);
    // Record only the deepest successfully tested stage of each failed
    // lookup. Count once even if several pages reject all four taps.
    var reason = 16u;
    for (var axis = 0u; axis < 3u; axis++) {
        if (axis_weights[axis] <= 0.) { continue; }
        let positive = h.n[axis] >= 0.;
        let index = (slot - 1u) * 6u + 2u * axis + u32(positive);
        var next = lc.heads[index];
        for (var count=0u; count<24u && next!=0u; count++) {
            let face = next - 1u;
            let tile = lc_projection(lc.pages[face], m);
            next = tile.next;
            let extent = lc_axis(tile.extent, axis);
            let p = lc_axis(pos - tile.center, axis);
            if (any(abs(p) > extent + vec3f(.5 * LC_BIAS))) {continue;}
            reason=max(reason,17u);
            // Clamp to texel centres. At the last centre keep the final pair
            // in bounds and give its upper tap full weight instead of wrapping.
            let card_uv = .5 + .5 * p.xy / extent.xy;
            let page = clamp(card_uv * f32(LC_WIDTH) - .5, vec2f(0.), vec2f(f32(LC_WIDTH - 1u)));
            let corner = min(vec2u(floor(page)), vec2u(LC_WIDTH - 2u));
            let r = page - vec2f(corner);
            let depth = .5 - .5 * select(-p.z, p.z, positive) / extent.z;
            let bias = LC_BIAS / extent.z;
            for (var tap = 0u; tap < 4u; tap++) {
                let delta = vec2u(tap & 1u, tap >> 1u);
                let t = lc.texels[lc_texel(face, corner + delta)];
                // Never borrow illumination from the neighboring triangle of a
                // different surface, even when its projected depth is identical.
                if (t.lit_depth.w < 0.) { continue; }
                reason = max(reason,18u);
                if (t.geometry != h.card.z) { continue; }
                reason = max(reason,19u);
                if (t.face.z != h.card.w) { continue; }
                reason = max(reason,20u);
                if (t.face.w != h.flags || t.face.y != h.card_material) { continue; }
                reason = max(reason,21u);
                if (dot(h.n, lc_decode_normal(t.face.x)) <= 0.) { continue; }
                reason = max(reason,22u);
                let visible = 1. - saturate((abs(depth - t.lit_depth.w) - bias) / (.25 * bias));
                let wxy = select(1. - r, r, delta != vec2u(0u));
                let weight = wxy.x * wxy.y * visible * axis_weights[axis];
                if (!(weight > 0.)) {continue;}
                // lr:weighted
                sum += weight * vec4f(t.lit_depth.xyz + sky * t.sky, 1.);
            }
        }
    }
    if (sum.w > 0.) {
        // lr:accepted
        lc_observe(8u);
        lc_coverage(h, 2u);
        if (m.owner.z != 0u && m.owner.z != RT_DYN_KIND_PERSON && m.owner.z != LC_GROVE_BLADES) {
            lc_observe(9u);
        }
        return vec4f(sum.xyz / sum.w, sum.w);
    }
    lc_observe(10u);
    lc_observe(reason);
    return vec4f(0.);
}
