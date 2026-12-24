// (`--bounce-by-ray`; bounce_by_ray.rs) In the kernel that lights the listed hits: the light
// that comes to a hit along one ray, read from the cell of what that ray hits. hit_cache.rs
// adds this with the cells' names (`lh_key`, `lh_toward`) and `br_face`, which is `lh_face`
// for a hit that no record holds.

// Behind the cells' tags: the mode (lab `bounce_by_ray`), a spare, the counts.
@group(2) @binding(32) var<storage, read_write> lh_tags: array<atomic<u32>>;
const BR_MODE: u32 = LH_CELLS;
const BR_RAYS: u32 = LH_CELLS + 2u;
const BR_CELL: u32 = LH_CELLS + 3u;
const BR_NONE: u32 = LH_CELLS + 4u;
const BR_SKY: u32 = LH_CELLS + 5u;

fn br_mode() -> u32 { return atomicLoad(&lh_tags[BR_MODE]); }

// The place of the cell of `key`. Nothing is made and nothing marked.
fn br_place(key: vec2u) -> u32 {
    for (var i = 0u; i < LH_BUCKET; i++) {
        if (atomicLoad(&lh_tags[key.x + i]) == key.y) { return key.x + i; }
    }
    return LH_NONE;
}

// A cell with light for a hit at `p` that a ray along `d` reached after `t`. A cell is as
// wide as the ray that made it asked, which was not this one: after the size this ray would
// ask, the next coarser, the next finer and the one above.
fn br_cell(p: vec3f, n: vec3f, d: vec3f, t: f32, what: u32) -> u32 {
    let size = max(max(t * LH_RAY, distance(p, rt.cam.xyz) * LH_EYE), LH_RAY_LEAST);
    for (var k = 0u; k < 4u; k++) {
        var wide = 1.;
        if (k == 1u) { wide = 2.; }
        if (k == 2u) { wide = .5; }
        if (k == 3u) { wide = 4.; }
        let key = lh_key(p, n, size * wide, what, 0u);
        var slot = br_place(key);
        if (slot == LH_NONE) { continue; }
        var seen = lh_cells[slot].state & 255u;
        if (seen == LH_VIEW) {
            slot = br_place(lh_toward(key, d, LH_TOWARDS));
            if (slot == LH_NONE) { continue; }
            seen = lh_cells[slot].state & 255u;
        }
        if (seen != 0u && seen < LH_WATER) { return slot; }
    }
    return LH_NONE;
}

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
    atomicAdd(&lh_tags[BR_RAYS], 1u);
    let q = rt_hit_trace(o, dir, 0., rt.fwd.w);
    let missed = q.kind == RAY_QUERY_INTERSECTION_NONE;
    let t = select(q.t, rt.fwd.w, missed);
    let sea = lh_sea(o, dir, t);
    if (missed && !sea) {
        atomicAdd(&lh_tags[BR_SKY], 1u);
        return br_sky(o, dir);
    }
    if (!sea) {
        let face = br_face(vec4u(q.instance_custom_data, q.instance_index, q.geometry_index, q.primitive_index), q);
        var nf = face.n * inverseSqrt(max(dot(face.n, face.n), 1e-30));
        if (dot(nf, dir) > 0.) { nf = -nf; }
        let slot = br_cell(o + dir * t, nf, dir, t, face.what);
        if (slot != LH_NONE) {
            atomicAdd(&lh_tags[BR_CELL], 1u);
            return lh_cells[slot].light;
        }
    }
    atomicAdd(&lh_tags[BR_NONE], 1u);
    return br_direct(rt_hit_shade(q, o, dir, 0., rt.fwd.w, false, 0.), o, dir);
}
