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
@compute @workgroup_size(8,8,1)
fn lc_capture(@builtin(global_invocation_id) id: vec3u) {
    let page = lc.pages[id.z];
    let m = lc.meshes[page.slot_face & 255u];
    let orientation = page.slot_face >> 16u;
    let axis = orientation / 2u;
    let side = select(-1., 1., (orientation & 1u) != 0u);
    let extent = lc_axis(page.extent, axis);
    let xy = (vec2f(id.xy) + .5) * (2. / f32(LC_WIDTH)) - 1.;
    let near = .01;
    let o = page.center + lc_world(vec3f(xy * extent.xy, side * (extent.z + near)), axis);
    let d = lc_world(vec3f(0., 0., -side), axis);
    let dst = lc_texel(id.z, id.xy);
// sf:SURFACE_LIGHTING&!PHOTOREAL&!TRACE_CUTOUTS+
    // Only the primary orthographic intersection can persist. Reevaluate
    // water, finish, light and shadows independently from the current scene.
    let limit = 2. * (extent.z + near);
    var h: RtHit;
    if (lc.settings.z == 0u) {
        h = rt_hit(o, d, 0., limit);
    } else {
        var hit: RayIntersection;
        if (lc.settings.z == 2u || (page.slot_face & 256u) != 0u) {
            var unused: RtHitMatrix;
            hit = rt_hit_stored(lc.intersections[dst], unused);
        } else {
            hit = rt_hit_trace(o, d, 0., limit);
            lc.intersections[dst] = rt_hit_store(hit);
        }
        h = rt_hit_shade(hit, o, d, 0., limit, false, 0.);
    }
// sf:SURFACE_LIGHTING&!PHOTOREAL&!TRACE_CUTOUTS-
    let h = rt_hit(o, d, 0., 2. * (extent.z + near));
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
            if (any(h.emissive > vec3f(0.))) { lc_observe(3u); }
        }
    }
    // Every texel, including an invalid one, is replaced on every update.
    // lr:invalidate
    lc.texels[dst] = value;
}
