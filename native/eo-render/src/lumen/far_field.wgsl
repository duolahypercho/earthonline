// Reflected walls and probe rays need the nearest far hit. Shadow rays
// can stop on the first blocker in either layer. Both always include the
// isolated far-city bit, even when motion-only guards split the near set.
fn fc_hit(o: vec3f, d: vec3f, first: f32, last: f32, shadow: bool) -> RayIntersection {
    let mask = RT_MASK_FAR_CITY | select(0u, RT_MASK_SCENE, shadow);
    let flags = RAY_FLAG_FORCE_OPAQUE | select(0u, RAY_FLAG_TERMINATE_ON_FIRST_HIT, shadow);
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(flags, mask, first, last, o, d));
    while (rayQueryProceed(&rq)) {}
    return rayQueryGetCommittedIntersection(&rq);
}

// A single distant layer in the existing TLAS, disjoint from detail.
// Both consumers call this only after their detailed traversal misses.
fn fc_far_query(o: vec3f, d: vec3f, eye: vec3f, bounds: vec2f, ceiling: vec2f) -> RayIntersection {
    var miss: RayIntersection;
    let run = length(d.xz);
    if (!(bounds.y > bounds.x && bounds.x > 0. && run >= 0.05)) { return miss; }
    // A conservative start: the origin may be anywhere inside the detailed scene.
    let offset = length(o.xz - eye.xz);
    let first = max(bounds.x - offset, 1.) / run;
    let last = bounds.y + offset;
    if (!(last > first)) { return miss; }
    if (ceiling.x > 0. && d.y >= 0. && o.y + d.y * first > ceiling.y + 2.) { return miss; }
    return fc_hit(o, d, first, last, false);
}

// fc:probe
// A probe sees the diffuse wall colour across its broad solid angle.
// This replaces only the incident sky. The directional cache keeps
// measuring visibility against the same near set as its motion guard.
fn fc_environment(o: vec3f, d: vec3f, sky: vec3f) -> vec3f {
    let bounds = bitcast<vec2f>(vec2i(rc.scroll_offset[0].w, rc.scroll_offset[1].w));
    let h = fc_far_query(o, d, rc.frame_rot.xyz, bounds, look.lx[15].zw);
    if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { return sky; }
    let g = rt_geos[h.instance_custom_data + h.geometry_index];
    if (((g.kind >> 8u) & 0x7fffffu) == 0u) { return sky; }
    let at = g.first_index + 3u * h.primitive_index;
    let i = vec3u(g.base_vertex) + vec3u(rt_idx[at], rt_idx[at + 1u], rt_idx[at + 2u]);
    let edge = cross(rt_vpos(i.y) - rt_vpos(i.x), rt_vpos(i.z) - rt_vpos(i.x));
    let n = normalize(select(edge, -edge, dot(edge, d) > 0.));
    let albedo = rt_srgb(unpack4x8unorm(rt_verts[i.x * 5u + 4u]).rgb);
    let bounce = albedo * (rt_rig_irradiance(n) / LK_PI);
    return mix(bounce, sky, clamp(1. - exp(-h.t / 3600.), 0., .68));
}
