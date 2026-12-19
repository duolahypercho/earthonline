// Earth temporal visibility adapter. Choose at most one of the original
// bilinear taps. Its unit-step neighbors do not inherit this proof.
var<private> proof_reason: u32;
var<private> proof_stamp: vec4u;
// lp:trial var<private> proof_queries: u32;
var<private> proof_prior: vec2i;
var<private> proof_distance: f32;

// The one-based lookup is private to this pass. Zero means the renderer
// has no unique static correspondence for the ray geometry.
struct HistoryObject {
    lo: vec3f, count: u32, hi: vec3f, first: u32,
    vertex: i32, kind: u32, duplicate: u32, material: u32, lod: vec4u,
}
@group(2) @binding(20) var<storage, read> history_owners: array<u32>;
@group(2) @binding(21) var<storage, read> history_objects: array<HistoryObject>;

fn proof_owner(h: RayIntersection) -> vec4u {
    if ((h.instance_custom_data & RT_DYN_BIT) != 0u) { return vec4u(0u); }
    let geo = h.instance_custom_data + h.geometry_index;
    if (geo >= arrayLength(&history_owners) || geo >= arrayLength(&rt_geos)) { return vec4u(0u); }
    let owner = history_owners[geo];
    if (owner == 0u || owner > arrayLength(&history_objects)) { return vec4u(0u); }
    let g = rt_geos[geo];
    let obj = history_objects[owner-1u];
    if ((g.kind & 0x800000ffu) != 4u || (obj.kind & 511u) != 4u ||
        obj.duplicate != 0u || obj.vertex < 0 || u32(obj.vertex) != g.base_vertex ||
        obj.first != g.first_index || h.primitive_index >= obj.count / 3u ||
        obj.material != g.material || g.material >= arrayLength(&rt_mats)) { return vec4u(0u); }
    // Transparent, masked, palette, dynamic and unsupported registrations
    // retain the original rejection. The same backface must be visible.
    let flags = rt_fetch_mat(g.material).flags;
    if ((flags & HISTORY_EXCLUDED_FLAGS) != 0u || h.instance_index >= 0x80000000u) { return vec4u(0u); }
    let side = select(0u, 0x80000000u, h.front_face);
    // lp:adjacent-stamp
    return vec4u(geo+1u, h.instance_index | side, h.primitive_index, g.material);
}

// Model depth uses rank five and slot 1..31, exactly as in draw.wgsl.
// Only reconcile the raster projection. Do not extend the independent
// visibility segment or use a nearest-slot search to forgive a depth miss.
fn proof_slot(geo: u32) -> u32 {
    let obj = history_objects[history_owners[geo]-1u];
    let pos = vec3i(round((obj.lo + obj.hi) * 50.));
    let hash = zstab_hash(bitcast<u32>(pos.x),bitcast<u32>(pos.y),bitcast<u32>(pos.z), (obj.material << 8u) ^ 4u);
    return 1u + hash % 31u;
}

fn proof_surface(eye: vec3f, ray: vec3f, vp: mat4x4f) -> vec4u {
    let reach = length(ray);
    if (!(reach > 0. && reach < rt.fade.y*2.)) { return vec4u(0u); }
    // Reject a mismatch larger than the floating-point roundoff budget
    // for the world-space BVH and reconstructed depth. This never shortens
    // the separate visibility test against a partition.
    let bound = abs(eye) + abs(ray);
    let uncertainty = 8. * 1.1920929e-7 * max(max(bound.x,bound.y),bound.z);
    let limit = reach + uncertainty;
    // Match the raster camera's reversed-Z near clipping plane z=w.
    // A partition passing through the eye must not become a t=0 owner.
    let origin = vp * vec4f(eye,1.);
    let slope = vp * vec4f(ray/reach,0.);
    let denom = slope.w - slope.z;
    if (!(denom > 0.)) { return vec4u(0u); }
    let near_t = (origin.z - origin.w)/denom;
    if (!(near_t > 0. && near_t < reach)) { return vec4u(0u); }
    proof_stamp = vec4u(0u);
    let surface = rt_hit_ex(eye, ray/reach, near_t, limit, false, limit+1.);
    proof_distance = surface.t - reach;
    if (!surface.hit) { proof_reason=12u; return vec4u(0u); }
    // t is a unit-ray distance. In perspective clip space clip.z=B+t*Z,
    // clip.w=t*W. Scaling clip.z by (1-e) moves t to t*B/(B-e*(B+t*Z)).
    if (proof_stamp.x == 0u) { proof_reason=14u; return vec4u(0u); }
    if (SF_Z_STABILIZE) {
        let slot = proof_slot(proof_stamp.x-1u);
        if (!(slot >= 1u && slot <= 31u && slope.w > 0.)) { proof_reason=15u; return vec4u(0u); }
        let eps = f32(ZSTAB_MAX_RANK - 5u)*ZSTAB_RANK_STEP + f32(slot)*ZSTAB_SLOT_STEP;
        let intercept = origin.z - slope.z/slope.w*origin.w;
        let den = intercept-eps*(intercept+surface.t*slope.z);
        if (!(intercept > 0. && den > 0.)) { proof_reason=15u; return vec4u(0u); }
        proof_distance = surface.t*(intercept/den)-reach;
    }
    if (!(abs(proof_distance) <= uncertainty)) { proof_reason=13u; return vec4u(0u); }
    return proof_stamp;
}

fn proof_candidate(hp: vec2i, q: vec2i, uv: vec2f, c: vec3f, g: vec4f) -> bool {
    // Reproject to the lattice actually sampled at even pixels. Require a
    // unique nearest candidate in both directions and leave ties unsupported.
    if (!(rt.prev_cam.w > 1.5)) { proof_reason = 1u; return false; }
    let size = rt.size.zw;
    let current = textureLoad(lp_support_in, hp, 0).xy;
    if (current.x != 0. || !lp_owns(current.y, vec2u(hp)*2u, size)) { proof_reason = 2u; return false; }
    if (!(all(uv >= vec2f(0.)) && all(uv < vec2f(1.)))) { proof_reason = 3u; return false; }
    let projected = uv * vec2f(size) - .5;
    proof_prior = q;
    if (any(q < vec2i(0)) || any(q >= vec2i(rt.size.xy)) ||
        !all(abs(projected-2.*vec2f(q)) < vec2f(1.))) { proof_reason = 3u; return false; }
    let previous = textureLoad(lp_support_prev, q, 0).xy;
    if (previous.x != 0. || !lp_owns(previous.y, vec2u(q)*2u, size)) { proof_reason = 4u; return false; }
    let pg = textureLoad(rt_in_c, q, 0);
    if (!(pg.w > 0. && pg.w < rt.fade.y && dot(pg.xyz,g.xyz) >= .8)) { proof_reason = 5u; return false; }
    let prior_pixel = vec2u(q)*2u;
    // Previous jittered texel center, exactly as for screen validation.
    let prior_ray = lp_history_ray(prior_pixel, size, pg.w);
    if (!(dot(prior_ray,prior_ray) > 0.)) { proof_reason = 6u; return false; }
    let point = rt.prev_cam.xyz - rt.cam.xyz + prior_ray;
    let clip = look.view_proj_rel * vec4f(point,1.);
    if (!(clip.w > 0.)) { proof_reason = 6u; return false; }
    let back = (clip.xy / clip.w * vec2f(.5,-.5)+.5)*vec2f(size)-.5;
    if (!all(abs(back-vec2f(hp)*2.) < vec2f(1.)) ||
        !all(back >= vec2f(-.5)) || !all(back < vec2f(size)-.5)) { proof_reason = 6u; return false; }
    let current_stamp = proof_surface(rt.cam.xyz,c,rt.cur_vp);
    if (current_stamp.x == 0u) { if (proof_reason == 0u) { proof_reason = 7u; } return false; }
    // lp:adjacent-current
    let prior_stamp = proof_surface(rt.prev_cam.xyz, prior_ray, rt.prev_vp);
    if (any(current_stamp != prior_stamp)) { if (proof_reason == 0u) { proof_reason = 8u; } return false; }
    // lp:history-observe inspection_route(50u,vec2u(hp),1u);
    let start = lp_origin(c, g.xyz, g.w);
    let segment = lp_origin(point, pg.xyz, pg.w)-start;
    let span = length(segment);
    proof_distance = span;
    if (!(span >= 0. && span < rt.fwd.w)) { proof_reason = 9u; return false; }
    if (span > 0.) {
        let obstacle = rt_hit_ex(start, segment / span, 0., span, false, span+1.);
        if (obstacle.hit) { proof_reason = 10u; return false; }
    }
    proof_reason = 11u;
    return true;
}
