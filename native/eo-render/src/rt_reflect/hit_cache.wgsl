// (`--reflect-hit-cache`; hit_cache.rs) What the opaque receivers' reflection
// rays hit, lit from Lumen's cells of the world (lumen/hit_cache.wgsl) by keys
// of their own. A ray from a rough surface takes its cell's light: the cell is
// no wider than the patch that the lobe sees there, or than what the resolve
// blends on the screen. A ray from a smooth surface is lit in full, but what
// the world cache sends to its hit comes from a cell. Every kernel only reads
// the cells while hits are lit. What the chosen rays found is put in after, so
// the same frame gives the same answers in any order of its rays.
const RH_ROUGH: f32 = 0.25;    // from here a ray takes its cell's light
const RH_EYE: f32 = 0.01;      // a cell's side for the distance from the eye
const RH_LOBE: f32 = 2.;       // and for the ray's length and the roughness squared
const RH_BOUNCE: f32 = 0.02;   // the side of a cell for the bounce alone
const RH_TOWARDS: f32 = 6.;    // the directions of a cell on metal, glass or lacquer: 6 x 6

// `asked` of these cells: answers held, their mean coverage and the last frame.
const RH_ASKS: u32 = 15u;
const RH_COVER: f32 = 4095.;

// A chosen ray's record once it is lit: ids its light, `RwRay.dir` its answer
// of the world cache. The first byte is LH_LIT.
const RH_ASKED: u32 = 0x100u;
const RH_WATER: u32 = 0x200u;
const RH_VIEW: u32 = 0x400u;

fn lh_frame() -> u32 { return u32(rr.prev_height.w) & LH_FRAMES; }

fn rh_wants(asked: u32) -> bool {
    return (asked & RH_ASKS) < LH_ASKS || ((lh_frame() - (asked >> 16u)) & 0xffffu) >= LH_ASK_REST;
}
// reflect:find
fn lh_eye() -> vec3f { return rr.cam.xyz; }
fn lh_ids(at: u32) -> vec4u { return rw_rays[at].rec.ids; }
fn lh_kept(at: u32) -> RayIntersection { return rw_kept(at); }
// By its receiver: the list's order is not the same twice.
fn lh_ray(at: u32) -> u32 { return rw_list.items[at]; }

// Find the ray's cell, and offer the ray to it if the cell wants a sample.
fn rh_find(at: u32, o: vec3f, d: vec3f, rough: f32) {
    lh_slots[at] = LH_NONE;
    let hit = rw_rays[at].rec.hit;
    let t = bitcast<f32>(hit.y);
    if (((hit.x >> 8u) & 255u) == RAY_QUERY_INTERSECTION_NONE || lh_sea(o, d, t)) { return; }
    // rh:all-in-full
    let face = lh_face(at);
    var n = face.n * inverseSqrt(max(dot(face.n, face.n), 1e-30));
    if (dot(n, d) > 0.) { n = -n; }
    let p = o + d * t;
    let far = distance(p, lh_eye());
    if (rough < RH_ROUGH) {
        let slot = lh_place(lh_key(p, n, max(far * RH_BOUNCE, LH_RAY_LEAST), 0u, 2u));
        if (slot == LH_NONE) { return; }
        lh_touch(slot);
        lh_slots[at] = slot | LH_BOUNCE;
        if (rh_wants(lh_cells[slot].asked)) { atomicMax(&lh_claims[slot], lh_rank(at)); }
        return;
    }
    let size = max(max(far * RH_EYE, RH_LOBE * rough * rough * t), LH_LEAST);
    let key = lh_key(p, n, size, face.what, 1u);
    var slot = lh_place(key);
    if (slot == LH_NONE) { return; }
    var state = lh_touch(slot);
    var toward = 0u;
    if ((state & 255u) == LH_VIEW) {
        slot = lh_place(lh_toward(key, d, RH_TOWARDS));
        if (slot == LH_NONE) { return; }
        state = lh_touch(slot);
        toward = LH_TOWARD;
    }
    if ((state & 255u) == LH_WATER) { return; }
    lh_slots[at] = slot | toward;
    if (lh_wants(state)) { atomicMax(&lh_claims[slot], lh_rank(at)); }
}

// List what is to be lit in full: a ray without a cell, one from a smooth
// surface, and the one that its cell chose.
@compute @workgroup_size(64)
fn rh_pick(@builtin(global_invocation_id) item: vec3<u32>) {
    let at = item.x;
    if (at >= atomicLoad(&rw_list.hits)) { return; }
    let word = lh_slots[at];
    if (word != LH_NONE) {
        if (atomicLoad(&lh_claims[word & LH_SLOT]) == lh_rank(at)) {
            lh_slots[at] = word | LH_WRITES;
        } else if ((word & LH_BOUNCE) == 0u) {
            return;
        }
    }
    let i = atomicAdd(&lh_list.hits, 1u);
    lh_list.items[i] = at;
    if (i % 64u == 0u) { atomicAdd(&lh_groups[0], 1u); }
}
// reflect:light
var<private> rh_at: u32;
var<private> rh_asked: bool;
var<private> rh_answer: vec4f;

// `rc_sample_irradiance` at the hit of the ray `rh_at`, or the mean of the
// answers that its cell holds.
fn rh_bounce(p: vec3f, n: vec3f, v: vec3f) -> vec4f {
    let word = lh_slots[rh_at];
    let writes = word < LH_MISS && (word & LH_WRITES) != 0u;
    if (word < LH_MISS) {
        let asked = lh_cells[word & LH_SLOT].asked;
        if ((asked & RH_ASKS) != 0u && !(writes && rh_wants(asked))) {
            let cover = f32((asked >> 4u) & 0xfffu) / RH_COVER;
            return vec4f(lh_cells[word & LH_SLOT].bounce / max(cover, 1e-4), cover);
        }
    }
    let answer = rc_sample_irradiance(p, n, v);
    if (writes) {
        let cover = clamp(answer.a, 0., 1.);
        rh_asked = true;
        rh_answer = vec4f(answer.rgb * cover, cover);
    }
    return answer;
}

// Keep a chosen ray's light for its cell, within the bound that every ray has.
fn rh_keep(h: RtHit, light: vec3f) {
    let word = lh_slots[rh_at];
    if (word >= LH_MISS || (word & LH_WRITES) == 0u) { return; }
    // Lacquer and glass mirror the sky along the ray, as metal does the room.
    let by_view = h.metal > LH_METAL || (h.flags & (RT_F_GLASS | RT_HF_CAR_PAINT)) != 0u;
    rw_rays[rh_at].rec.hit.x = LH_LIT | select(0u, RH_ASKED, rh_asked)
        | select(0u, RH_WATER, (h.flags & RT_HF_WATER) != 0u)
        | select(0u, RH_VIEW, by_view && (word & LH_TOWARD) == 0u);
    let bounded = lr_limit_ray(max(light, vec3f(0.)), max(look.key.w, 0.));
    rw_rays[rh_at].rec.ids = vec4u(bitcast<vec3u>(bounded), 0u);
    rw_rays[rh_at].dir = rh_answer;
}
// reflect:finish
// What the chosen rays found, into their cells.
@compute @workgroup_size(64)
fn rh_learn(@builtin(global_invocation_id) item: vec3<u32>) {
    if (item.x >= atomicLoad(&lh_list.hits)) { return; }
    let at = lh_list.items[item.x];
    let word = lh_slots[at];
    let kept = rw_rays[at];
    let flags = kept.rec.hit.x;
    if (word >= LH_MISS || (word & LH_WRITES) == 0u || (flags & 255u) != LH_LIT) { return; }
    let slot = word & LH_SLOT;
    let was = lh_cells[slot];
    if ((flags & RH_ASKED) != 0u) {
        let seen = min((was.asked & RH_ASKS) + 1u, LH_ASKS);
        var mean = kept.dir;
        if (seen > 1u) {
            let held = vec4f(was.bounce, f32((was.asked >> 4u) & 0xfffu) / RH_COVER);
            mean = held + (mean - held) / f32(seen);
        }
        lh_cells[slot].bounce = mean.rgb;
        lh_cells[slot].asked = seen | (u32(round(clamp(mean.a, 0., 1.) * RH_COVER)) << 4u) | (lh_frame() << 16u);
    }
    if ((word & LH_BOUNCE) != 0u) { return; }
    let toward = (word & LH_TOWARD) != 0u;
    let seen = min((was.state & 255u) + 1u, select(LH_KEEP, LH_KEEP_METAL, toward));
    var mean = bitcast<vec3f>(kept.rec.ids.xyz);
    if (seen > 1u) { mean = was.light + (mean - was.light) / f32(seen); }
    lh_cells[slot].light = mean;
    lh_cells[slot].state = select(select(seen, LH_VIEW, (flags & RH_VIEW) != 0u), LH_WATER, (flags & RH_WATER) != 0u)
        | (lh_frame() << 8u);
}

// The rays that take their cell's light. `find` has written their geometry.
@compute @workgroup_size(64)
fn rh_finish(@builtin(global_invocation_id) item: vec3<u32>) {
    let at = item.x;
    if (at >= atomicLoad(&rw_list.hits)) { return; }
    let word = lh_slots[at];
    if (word >= LH_MISS || (word & LH_BOUNCE) != 0u) { return; }
    let t = min(bitcast<f32>(rw_rays[at].rec.hit.y), rr.fwd.w);
    textureStore(rr_out_a, vec2i(rw_receiver(rw_list.items[at]).xy), vec4f(lh_cells[word & LH_SLOT].light, t));
}
