// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// Orthographic material and light capture using the submitted Earth TLAS.
// The single-page projection corresponds to LumenSceneCardCapture.cpp
// FCardPageRenderData::CacheProjectionMatrix. Earth uses first hits on
// real geometry instead of an offscreen raster of the primitive list.
// No surface lookup is inserted into this pipeline.
const RT_PASS_GI: bool = true;
fn lc_world(p: vec3f, axis: u32) -> vec3f {
    if (axis == 0u) { return p.zxy; }
    if (axis == 1u) { return p.yzx; }
    return p;
}
// One invocation shades one opaque texel at sky=0 and sky=1. Its
// direct visibility and local lamp list depend on the hit, not sky.
// Keep them private to the invocation so edits and moving lights are
// immediately reflected, including lights behind the camera.
var<private> lc_sunlight: f32;
var<private> lc_lamps: vec4f;
var<private> lc_specular: vec3f;
fn lc_sun(sky: f32, origin: vec3f, light: vec3f, reach: f32) -> f32 {
    if (sky == 0.) { lc_sunlight = rt_sun_visible(origin,light,reach); }
    return lc_sunlight;
}
fn lc_local(sky: f32, p: vec3f, n: vec3f, hit: RtHit, v: vec3f, spec: ptr<function,vec3f>) -> vec4f {
    if (sky == 0.) {
        lc_lamps = rt_eval_local_lights(p,n,hit,v,spec);
        lc_specular = *spec;
    } else {
        *spec = lc_specular;
    }
    return lc_lamps;
}
fn lc_lighting(h: RtHit, origin: vec3f, ray: vec3f, sky: f32) -> vec3f {
    let reach = bitcast<f32>(lc.settings.w);
// sf:RT_REFINE-
    return rt_hit_light(h, origin, ray, sky, reach);
// sf:RT_REFINE&!SURFACE_LIGHTING+
    return rt_hit_light(h, origin, ray, sky, reach, .55);
// sf:RT_REFINE&SURFACE_LIGHTING+
    return rt_hit_light(h, origin, ray, sky, reach, 1.);
// sf:end
}
// sf:SURFACE_LIGHTING&!PHOTOREAL+
// A coarse hit only vetoes reuse. Retrace with the original acceptance
// rules, including alpha gaps and a ray starting inside a stand-in. Test
// the entire segment so a moving blocker can also invalidate a cached miss.
fn lc_moving(o: vec3f, d: vec3f, limit: f32) -> bool {
    var query: ray_query;
    // Traverse the ordinary scene. Force candidates even on opaque BLASes
    // so a static face cannot hide a mover or terminate the guard.
    let flags = RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_NO_OPAQUE;
    rayQueryInitialize(&query, rt_acc, RayDesc(flags, RT_MASK_SCENE, 0., limit, o, d));
    while (rayQueryProceed(&query)) {
        let c = rayQueryGetCandidateIntersection(&query);
        if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE && (c.instance_custom_data & RT_DYN_BIT) != 0u) {
            rayQueryConfirmIntersection(&query);
        }
    }
    return rayQueryGetCommittedIntersection(&query).kind != RAY_QUERY_INTERSECTION_NONE;
}
// sf:end
// Each 8x8 capture tile shares the ordered light mask of its centre
// cell. Build it from this dispatch's merged grid, even on a resident
// page. A different X or Z bin, including a slanted or deep surface,
// falls back to the original point lookup. Short lists and unbinned
// interior fixtures still use the native sequential cursor.
var<workgroup> lc_tile_bins: vec2u;
var<workgroup> lc_tile_lights: array<u32,32>;
fn lc_tile_prepare(id: vec2u, center: vec3f, extent: vec2f, axis: u32) {
    let lane = (id.y & 7u)*8u + (id.x & 7u);
    if (lane == 0u && (lc.settings.z & 16u) != 0u) {
        lc_tile_bins = vec2u(0u);
        lc_observe(99u);
    } else if (lane == 0u) {
        let uv = vec2f((id / 8u) * 8u + 4u) * (2. / f32(LC_WIDTH)) - 1.;
        let p = center + lc_world(vec3f(uv * extent,0.),axis);
        let cap = min(u32(rt_water.lights.z + .5),1024u);
        let count = select(0u,min(cap,rt_local_count[0]),rt_water.lights.x > 0. && look.sources.x <= .5);
        let c = rt_candidates(p,count);
        lc_tile_bins = vec2u(c.x,c.z);
        lc_observe(select(99u,98u,c.x != 0u));
        var words = c.words;
        while (words != 0u) {
            let word = firstTrailingBit(words);
            words &= words - 1u;
            lc_tile_lights[word] = rt_local_count[c.x+1u+word] & rt_local_count[c.z+1u+word];
            lc_observe(102u);
        }
    }
    workgroupBarrier();
}
fn lc_tile_word(x: u32, z: u32, word: u32) -> u32 {
    if ((lc.settings.z & 16u) != 0u || any(lc_tile_bins != vec2u(x,z))) {
        lc_observe(101u);
        return rt_local_count[x+1u+word] & rt_local_count[z+1u+word];
    }
    let mask = lc_tile_lights[word];
    // An observed frame checks every consumed word against the grid.
    // Keep this second read out of the ordinary capture.
    if (lc.settings.y != 0u) {
        lc_observe(100u);
        let live = rt_local_count[x+1u+word] & rt_local_count[z+1u+word];
        if (live != mask) {
            lc_observe(103u);
            return live;
        }
    }
    return mask;
}
@compute @workgroup_size(8,8,1)
fn lc_capture(@builtin(global_invocation_id) id: vec3u) {
    let page = lc_page(id.z);
    let m = lc.meshes[page.slot_face & 255u];
    let orientation = page.slot_face >> 16u;
    let axis = orientation / 2u;
    let side = select(-1., 1., (orientation & 1u) != 0u);
    let extent = lc_axis(page.extent, axis);
    // lc:prepare-lights
    let xy = (vec2f(id.xy) + .5) * (2. / f32(LC_WIDTH)) - 1.;
    let near = .01;
    let o = page.center + lc_world(vec3f(xy * extent.xy, side * (extent.z + near)), axis);
    let d = lc_world(vec3f(0., 0., -side), axis);
    let dst = lc_texel(id.z, id.xy);
// sf:SURFACE_LIGHTING&!PHOTOREAL+
    // Only the primary orthographic intersection can persist. Reevaluate
    // water, finish, light and shadows independently from the current scene.
    let limit = 2. * (extent.z + near);
    var h: RtHit;
    let mode = lc.settings.z & 3u;
    // Bit 9 marks a masked source or a potential blocker of this segment.
    // Both covered texels and holes must be evaluated with the current mask.
    if (mode == 0u || m.owner.z != 0u || (page.slot_face & 512u) != 0u) {
        h = rt_hit(o, d, 0., limit);
        lc_observe(73u);
    } else {
        var occupied = false;
        if ((lc.settings.z & 4u) != 0u) {
            lc_observe(74u);
            occupied = lc_moving(o, d, limit);
        }
        let retained = mode == 2u || (page.slot_face & 256u) != 0u;
        var hit: RayIntersection;
        if (occupied) {
            // Keep any known static record underneath a passing mover. A
            // newly allocated page must forget its previous physical owner.
            if (!retained) { lc.intersections[dst].hit.x = RT_REC_NONE; }
            hit = rt_hit_trace(o, d, 0., limit);
            lc_observe(73u);
            lc_observe(75u);
        } else if (retained && (lc.intersections[dst].hit.x & 255u) == RT_REC_TRACED) {
            var unused: RtHitMatrix;
            hit = rt_hit_stored(lc.intersections[dst], unused);
            lc_observe(72u);
        } else {
            hit = rt_hit_trace(o, d, 0., limit); // lc:primary
            lc.intersections[dst] = rt_hit_store(hit);
            lc_observe(73u); // lc:primary
        }
        h = rt_hit_shade(hit, o, d, 0., limit, false, 0.);
    }
// sf:SURFACE_LIGHTING&!PHOTOREAL-
    let h = rt_hit(o, d, 0., 2. * (extent.z + near));
    lc_observe(73u);
// sf:end
    var value: LcTexel;
    value.lit_depth.w = -1.;
    if (!lc_selectable(h) || any(h.card.xy != m.owner.xy) || dot(h.n,-d) <= 0.) {
        lc_observe(1u);
    } else {
        let depth = (h.t - near) / (2. * extent.z);
        if (depth < -.0001 || depth > 1.0001) {
            lc_observe(2u);
        } else {
            // Keep the receiver's actual sky visibility independent from
            // the captured material, direct lighting and emissive response.
            let base = lc_lighting(h,o,d,0.);
            value.lit_depth = vec4f(base, saturate(depth));
            value.sky = lc_lighting(h,o,d,1.) - base;
            value.geometry = h.card.z;
            value.material = vec4u(pack2x16float(h.albedo.xy),pack2x16float(vec2f(h.albedo.z,lc_finish(h).x)),
                pack2x16float(h.emissive.xy), pack2x16float(vec2f(h.emissive.z,lc_finish(h).y)));
            value.face = vec4u(lc_encode_normal(h.n),h.card_material,h.card.w,h.flags);
            lc_observe(0u);
            lc_coverage(h, 0u);
            if (any(h.emissive > vec3f(0.))) { lc_observe(3u); }
        }
    }
    // Every texel, including an invalid one, is replaced on every update.
    // lr:invalidate
    lc.texels[dst] = value;
}
