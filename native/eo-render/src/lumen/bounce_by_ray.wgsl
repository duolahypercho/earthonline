// (`--bounce-by-ray`; bounce_by_ray.rs) In the kernel that lights the listed hits: the light
// that comes to a hit along one ray, read from the cell of what that ray hits. hit_cache.rs
// adds this with the cells' names (`lh_key`, `lh_toward`) and `br_face`, which is `lh_face`
// for a hit that no record holds.

// The mode, the counts and the lookup are cell_lookup.wgsl.
fn br_mode() -> u32 { return atomicLoad(&lh_tags[LH_CELLS]); }

// What leaves a hit that has no cell: the sun on it, with its one shadow ray, and its own
// emission. No lamps and no further bounce: this runs in the same thread as the first hit.
fn br_direct(h: RtHit, o: vec3f, d: vec3f) -> vec3f {
    let p = o + d * h.t;
    if ((h.flags & RT_HF_WATER) != 0u) {
        return rt_eval_water_radiance(p, h.n, d, h.albedo, 1., rt.fwd.w, false, false);
    }
    var e = vec3f(0.);
    let l = look.key_dir.xyz;
    let nl = max(dot(h.n, l), 0.);
    if (nl > 0. && look.sun.y > -.04 && look.key_dir.w > 0.) {
        e = look.key.xyz * (nl * rt_sun_visible(p + h.n * .004, l, rt.fwd.w) * rt_solar_transmission());
    }
    return clamp(h.albedo, vec3f(0.), vec3f(.92)) * e / LK_PI + rt_emitted(h);
}

// sf:ROOM_DIFFUSE+
// With no cached answer the incoming path used to stop at direct light.
// Continue it once, sampling the cosine hemisphere so rho * Li is the
// diffuse estimator. Keep a cached hit authoritative and never add the
// same sun term a second time. Escapes use the usual seal and portal rule.
fn br_indoor_return(h: RtHit, o: vec3f, d: vec3f) -> vec3f {
    let p = o + h.t * d;
    let start = p + .004 * h.n;
    if ((h.flags & (RT_HF_WATER | RT_F_GLASS)) != 0u ||
        rt_iv_eval(o).seal_sky <= .05 || rt_iv_eval(start).seal_sky <= .05) {
        return vec3f(0.);
    }
    let rho = clamp(h.albedo, vec3f(0.), vec3f(.92));
    var transmit = vec3f(0.);
// sf:ROOM_DIFFUSE&INTERIOR_DAYLIGHT&LIGHT_FIELD+
    transmit = rt_cloth_daylight(h, p, rt.fwd.w);
// sf:ROOM_DIFFUSE+
    let uv = rt_rand2(bitcast<vec2u>(d.xy), bitcast<u32>(d.z), 0xc15au);
    let dir = rt_cosine(h.n, uv);
    let q = rt_hit_trace(start, dir, .001, rt.fwd.w);
    let missed = q.kind == RAY_QUERY_INTERSECTION_NONE;
    let t = select(q.t, rt.fwd.w, missed);
    let sea = lh_sea(start, dir, t);
    if (!sea && missed) { return transmit + rho * br_sky(start, dir); }
    if (!sea) {
        let face = br_face(vec4u(q.instance_custom_data, q.instance_index, q.geometry_index, q.primitive_index), q);
        let a = face.n * inverseSqrt(max(dot(face.n, face.n), 1e-30));
        let nf = select(a, -a, dot(a, dir) > 0.);
        let slot = br_cell(start + dir * t, nf, dir, t, face.what);
        if (slot != LH_NONE) { return transmit + rho * lh_cells[slot].light; }
    }
    let last = rt_hit_shade(q, start, dir, 0., rt.fwd.w, false, 0.);
    return transmit + rho * br_direct(last, start, dir);
}
// sf:end

// The radiance that comes to the hit at `p0` (face `n`, reached after `t0`) along one
// cosine-weighted ray, so albedo times it is what the hit sends back.
fn br_incoming(at: u32, p0: vec3f, n: vec3f, t0: f32) -> vec3f {
    // The directions follow one sequence per cell, by the number of the sample.
    var who = vec2u(at & 0xffffu, at >> 16u);
    var number = lh_frame();
    let word = lh_slots[at];
    if (word < LH_MISS) {
        let slot = word & LH_SLOT;
        who = vec2u(slot & 0xffffu, slot >> 16u);
        let seen = lh_cells[slot].state & 255u;
        number = select(LH_QUICK + lh_frame() / LH_REST, seen, seen < LH_QUICK);
    }
    let dir = rt_cosine(n, rt_rand2(who, number, 0x6b1u));
    // off the face, by more where the hit's point is less exact
    let o = p0 + n * clamp(t0 * .0005, .0015, .02);
    br_tally(0u);
    let q = rt_hit_trace(o, dir, 0., rt.fwd.w);
    let missed = q.kind == RAY_QUERY_INTERSECTION_NONE;
    let t = select(q.t, rt.fwd.w, missed);
    let sea = lh_sea(o, dir, t);
    if (missed && !sea) {
        br_tally(3u);
        return br_sky(o, dir);
    }
    if (!sea) {
        let face = br_face(vec4u(q.instance_custom_data, q.instance_index, q.geometry_index, q.primitive_index), q);
        var nf = face.n * inverseSqrt(max(dot(face.n, face.n), 1e-30));
        if (dot(nf, dir) > 0.) { nf = -nf; }
        let slot = br_cell(o + dir * t, nf, dir, t, face.what);
        if (slot != LH_NONE) {
            br_tally(1u);
            return lh_cells[slot].light;
        }
    }
    br_tally(2u);
// sf:ROOM_DIFFUSE+
    let uncached = rt_hit_shade(q, o, dir, 0., rt.fwd.w, false, 0.);
    return br_direct(uncached, o, dir) + br_indoor_return(uncached, o, dir);
// sf:ROOM_DIFFUSE-
    return br_direct(rt_hit_shade(q, o, dir, 0., rt.fwd.w, false, 0.), o, dir);
// sf:end
}
