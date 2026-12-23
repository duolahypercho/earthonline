// (`--lumen-hit-cache`; hit_cache.rs) The light that leaves a ray's hit, held in
// cells of the world. A cell is a small cube, one facing and one material. Its
// side grows with the ray's length and with the distance from the eye, so it
// stays inside the patch that the ray stands for. It holds the running mean of
// full evaluations at the hits of its own rays: a cell asks for one more sample
// now and then, one of the rays that end in it gives it, and all of them take
// the mean. What leaves metal depends on where it is seen from, so a cell on
// metal only says so and each direction has a cell of its own.
struct LhCell {
    light: vec3f,
    // samples held in the low byte, the frame of the last one above it
    state: u32,
    // what the world cache sends here, which takes up to 24 rays to ask
    bounce: vec3f,
    // as `state`
    asked: u32,
}
// The rays to light in full: hits from the front, misses from the back.
struct LhList { hits: atomic<u32>, misses: atomic<u32>, items: array<u32> }

const LH_CELLS: u32 = 2097152u;
const LH_BUCKET: u32 = 8u;
const LH_LEAST: f32 = 0.03125;    // the smallest side of a cell, m
const LH_RAY_LEAST: f32 = 0.0625; // the smallest for a ray of the gather
const LH_RAY: f32 = 0.25;         // the largest side for a ray's length
const LH_EYE: f32 = 0.02;         // and for the distance from the eye
const LH_LEVELS: f32 = 13.;
const LH_QUICK: u32 = 8u;         // samples taken in successive frames
const LH_REST: u32 = 8u;          // frames between samples after those
const LH_KEEP: u32 = 8u;          // samples the running mean holds
const LH_METAL: f32 = 0.5;        // above this the light depends on the view
const LH_TOWARDS: f32 = 3.;       // the directions of a cell on metal: 3 x 3 over the sphere
const LH_KEEP_METAL: u32 = 16u;   // its mean, which one scattered ray a sample makes noisy
const LH_IDLE: u32 = 64u;         // frames unused before a cell is given up
const LH_SWEEPS: u32 = 16u;       // frames to look at every cell once
const LH_FRAMES: u32 = 0xffffffu; // the frame counter's bits in `state`
const LH_ASKS: u32 = 4u;          // answers the mean of the bounce holds
const LH_ASK_REST: u32 = 32u;     // frames between them after the first ones
// In place of the samples:
const LH_VIEW: u32 = 255u;        // the light depends on the view, see the cells by direction
const LH_WATER: u32 = 254u;       // every ray is lit in full

// A ray's word in `lh_slots`: a cell, whether it holds the bounce alone or is
// one by direction, and whether this ray writes it.
const LH_SLOT: u32 = 0x1fffffffu;
const LH_BOUNCE: u32 = 0x20000000u;
const LH_TOWARD: u32 = 0x40000000u;
const LH_WRITES: u32 = 0x80000000u;
const LH_MISS: u32 = 0xfffffffeu;
const LH_NONE: u32 = 0xffffffffu; // light it in full
// A stored ray's state once it is lit (after RT_REC_TRACED).
const LH_LIT: u32 = 3u;

@group(2) @binding(28) var<storage, read_write> lh_slots: array<u32>;
@group(2) @binding(29) var<storage, read_write> lh_list: LhList;
@group(2) @binding(31) var<storage, read_write> lh_cells: array<LhCell>;
// hit:gather
fn lh_frame() -> u32 { return u32(rt.cam.w) & LH_FRAMES; }
// hit:place
// A set of rays adds `lh_frame`, `lh_ray`, `lh_eye` and its stored hits:
// `lh_ids` and `lh_kept`.
@group(2) @binding(30) var<storage, read_write> lh_groups: array<atomic<u32>, 6>;
@group(2) @binding(32) var<storage, read_write> lh_tags: array<atomic<u32>>;
@group(2) @binding(33) var<storage, read_write> lh_claims: array<atomic<u32>>;
@group(2) @binding(34) var<storage, read_write> lh_used: array<atomic<u32>>;

// Any one of a cell's rays may give its sample. Ranking them by a permutation
// of `lh_ray`, which names a ray the same in every run, makes the choice the
// same too.
fn lh_rank(at: u32) -> u32 {
    return max(rt_pcg(lh_ray(at) ^ (lh_frame() * 0x9e3779b9u)), 1u);
}

fn lh_mix(seed: vec4u) -> vec4u {
    var v = seed * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> vec4u(16u);
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

// One of the octahedron's `side` x `side` squares. With 5, straight up, the axes
// and the diagonals between them are all well inside a square of their own.
fn lh_facing(n: vec3f, side: f32) -> u32 {
    var p = n.xz / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.y < 0.) { p = (1. - abs(p.yx)) * select(vec2f(-1.), vec2f(1.), p >= vec2f(0.)); }
    let q = vec2u(clamp(floor((p * .5 + .5) * side), vec2f(0.), vec2f(side - 1.)));
    return q.y * u32(side) + q.x;
}

// The hash of the cell at `p` no wider than `size`: a bucket and a tag that is
// never zero. `owner` parts the sets of rays whose light is not the same.
fn lh_key(p: vec3f, n: vec3f, size: f32, what: u32, owner: u32) -> vec2u {
    let level = clamp(floor(log2(size / LH_LEAST)), 0., LH_LEVELS);
    let side = LH_LEAST * exp2(level);
    // A step along the normal keeps faces that lie on a cell's border in one
    // cell. The layer parts surfaces that lie behind each other.
    let q = vec3i(floor((p + n * (.3 * side)) / side));
    let across = round(n * 8.) * .125;
    let layer = i32(floor(dot(p, across) / (.5 * side) + .37));
    let a = lh_mix(vec4u(bitcast<vec3u>(q), bitcast<u32>(layer)));
    let b = lh_mix(a ^ vec4u(what, u32(level) | (lh_facing(n, 5.) << 8u) | (owner << 16u), 0x9e3779b9u, 0x7f4a7c15u));
    return vec2u(b.x % (LH_CELLS / LH_BUCKET) * LH_BUCKET, max(b.y, 1u));
}

// The hash of the cell of `key` as it is seen along `d`, one of `side` x `side`
// directions.
fn lh_toward(key: vec2u, d: vec3f, side: f32) -> vec2u {
    let b = lh_mix(vec4u(key, lh_facing(d, side), 0x2545f491u));
    return vec2u(b.x % (LH_CELLS / LH_BUCKET) * LH_BUCKET, max(b.y, 1u));
}

// The cell of `key`, made if it is not there yet. LH_NONE where its bucket is
// full. Nothing leaves a bucket in this pass, and every ray tries the free
// places in the same order, so a cell has one place.
fn lh_place(key: vec2u) -> u32 {
    for (var i = 0u; i < LH_BUCKET; i++) {
        if (atomicLoad(&lh_tags[key.x + i]) == key.y) { return key.x + i; }
    }
    for (var i = 0u; i < LH_BUCKET; i++) {
        let slot = key.x + i;
        loop {
            let was = atomicLoad(&lh_tags[slot]);
            if (was == key.y) { return slot; }
            if (was != 0u) { break; }
            let put = atomicCompareExchangeWeak(&lh_tags[slot], 0u, key.y);
            if (put.exchanged || put.old_value == key.y) { return slot; }
        }
    }
    return LH_NONE;
}

// Keep a cell for another LH_IDLE frames. Its samples and their age.
fn lh_touch(slot: u32) -> u32 {
    if (atomicLoad(&lh_used[slot]) != lh_frame()) { atomicStore(&lh_used[slot], lh_frame()); }
    return lh_cells[slot].state;
}

// Whether the sea's plane lies before `t`. Its shore is left to the full
// evaluation, which finds the water itself.
fn lh_sea(o: vec3f, d: vec3f, t: f32) -> bool {
    return rt_water.sea.y > .5 && o.y > rt_water.sea.x + .01 && d.y < -1e-4 && (rt_water.sea.x - o.y) / d.y < t;
}

// The direction of a stored hit's face and what it is made of, as `rt_hit_ex`
// finds them before it reads any texture.
struct LhFace { n: vec3f, what: u32 }
fn lh_face(at: u32) -> LhFace {
    let id = lh_ids(at);
    if ((id.x & RT_DYN_BIT) != 0u) {
        let ib = (id.x & 0x7fffffu) * RT_DYN_INST_WORDS;
        let part = rt_dyn[ib + 4u] + id.z;
        let gb = RT_DYN_GEO_BASE_W + part * RT_DYN_GEO_WORDS;
        let v = rt_dyn[gb];
        let ia = RT_DYN_IDX_BASE_W + rt_dyn[gb + 1u] + 3u * id.w;
        let i0 = v + rt_dyn[ia];
        let p0 = rt_dyn_vpos(i0);
        let p1 = rt_dyn_vpos(v + rt_dyn[ia + 1u]);
        let p2 = rt_dyn_vpos(v + rt_dyn[ia + 2u]);
        let h = lh_kept(at);
        let n = rt_dynamic_normal(cross(p1 - p0, p2 - p0), h.object_to_world, h.world_to_object, rt_dyn[ib + 5u]);
        // The vertex's tag tells paint, glass and lamps apart, the instance's
        // colour one car from the next.
        let tag = rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 4u] >> 24u;
        let colour = rt_dyn[ib] ^ (rt_dyn[ib + 1u] << 7u) ^ (rt_dyn[ib + 2u] << 13u);
        return LhFace(n, 0x80000000u ^ colour ^ (part << 8u) ^ tag);
    }
    let g = rt_geos[id.x + id.z];
    let first = g.first_index + 3u * id.w;
    let i0 = g.base_vertex + rt_idx[first];
    let p0 = rt_vpos(i0);
    let p1 = rt_vpos(g.base_vertex + rt_idx[first + 1u]);
    let p2 = rt_vpos(g.base_vertex + rt_idx[first + 2u]);
    // A kit piece's vertex names its entry of the shared palette.
    let entry = select(0u, rt_verts[i0 * 5u + 4u] >> 24u, (g.kind & 255u) == 5u);
    return LhFace(cross(p1 - p0, p2 - p0), g.material + entry);
}

fn lh_wants(state: u32) -> bool {
    let seen = state & 255u;
    if (seen == 0u) { return true; }
    let age = (lh_frame() - (state >> 8u)) & LH_FRAMES;
    return age >= select(LH_REST, 1u, seen < LH_QUICK);
}
// hit:find
fn lh_eye() -> vec3f { return rt.cam.xyz; }
fn lh_ids(at: u32) -> vec4u { return lp_rays[at].rec.ids; }
fn lh_kept(at: u32) -> RayIntersection { return lp_kept(at); }

// Find the ray's cell, and offer the ray to it if it wants a sample.
fn lh_find(at: u32, o: vec3f, d: vec3f) {
    lh_slots[at] = LH_NONE;
    let hit = lp_rays[at].rec.hit;
    if ((hit.x & 255u) != RT_REC_TRACED) { return; }
    let missed = ((hit.x >> 8u) & 255u) == RAY_QUERY_INTERSECTION_NONE;
    let t = select(bitcast<f32>(hit.y), rt.fwd.w, missed);
    if (lh_sea(o, d, t)) { return; }
    if (missed) { lh_slots[at] = LH_MISS; return; }
    // lh:all-in-full
    let face = lh_face(at);
    var n = face.n * inverseSqrt(max(dot(face.n, face.n), 1e-30));
    if (dot(n, d) > 0.) { n = -n; }
    let p = o + d * t;
    let size = max(max(t * LH_RAY, distance(p, lh_eye()) * LH_EYE), LH_RAY_LEAST);
    let key = lh_key(p, n, size, face.what, 0u);
    var slot = lh_place(key);
    if (slot == LH_NONE) { return; }
    var state = lh_touch(slot);
    var toward = 0u;
    if ((state & 255u) == LH_VIEW) {
        slot = lh_place(lh_toward(key, d, LH_TOWARDS));
        if (slot == LH_NONE) { return; }
        state = lh_touch(slot);
        toward = LH_TOWARD;
    }
    if ((state & 255u) == LH_WATER) { return; }
    lh_slots[at] = slot | toward;
    if (lh_wants(state)) { atomicMax(&lh_claims[slot], lh_rank(at)); }
}

// List what is to be lit in full: a miss, a ray without a cell, and the ray
// that its cell chose.
fn lh_pick(at: u32) {
    if ((lp_rays[at].rec.hit.x & 255u) != RT_REC_TRACED) { return; }
    let slot = lh_slots[at];
    if (slot == LH_MISS) {
        let i = atomicAdd(&lh_list.misses, 1u);
        lh_list.items[arrayLength(&lh_list.items) - 1u - i] = at;
        if (i % 64u == 0u) { atomicAdd(&lh_groups[3], 1u); }
        return;
    }
    if (slot != LH_NONE) {
        if (atomicLoad(&lh_claims[slot & LH_SLOT]) != lh_rank(at)) { return; }
        lh_slots[at] = slot | LH_WRITES;
    }
    let i = atomicAdd(&lh_list.hits, 1u);
    lh_list.items[i] = at;
    if (i % 64u == 0u) { atomicAdd(&lh_groups[0], 1u); }
}

// Give up the cells that no ray has ended in for a while.
@compute @workgroup_size(64)
fn lh_sweep(@builtin(global_invocation_id) item: vec3<u32>) {
    let slot = item.x + (lh_frame() % LH_SWEEPS) * (LH_CELLS / LH_SWEEPS);
    if (atomicLoad(&lh_tags[slot]) == 0u) { return; }
    if (((lh_frame() - atomicLoad(&lh_used[slot])) & LH_FRAMES) > LH_IDLE) {
        atomicStore(&lh_tags[slot], 0u);
        lh_cells[slot].state = 0u;
        lh_cells[slot].asked = 0u;
    }
}
// hit:probe-pick
fn lh_ray(at: u32) -> u32 { return at; }
@compute @workgroup_size(8, 8)
fn lh_pick_rays(@builtin(workgroup_id) lh_group: vec3<u32>, @builtin(local_invocation_id) lh_lane: vec3<u32>) {
    let listed = lp_probes.items[lh_group.x];
    lh_pick(lp_ray_index(vec2u(listed & 0xffffu, listed >> 16u) * 8u + lh_lane.xy));
}
// hit:list-pick
// By its receiver: the list's order is not the same twice. The top bit parts
// it from the probes' rays, whose claims are still there.
fn lh_ray(at: u32) -> u32 { return 0x80000000u | (lp_list.items[at / 8u] * 8u + at % 8u); }
@compute @workgroup_size(64)
fn lh_pick_rays(@builtin(global_invocation_id) item: vec3<u32>) {
    if (item.x < 8u * atomicLoad(&lp_list.count)) { lh_pick(item.x); }
}
// hit:light
var<private> lh_learned: bool;

// A miss as `rt_hit_ex` returns it.
fn lh_missed(reach: f32) -> RtHit {
    var h: RtHit;
    h.t = reach;
    h.n = vec3f(0., 1., 0.);
    return h;
}

// Give the cell this ray's light, if the ray was chosen for it. The firefly
// bound of the gather holds for each sample, as it does for each ray.
fn lh_learn(at: u32, h: RtHit, light: vec3f) {
    let word = lh_slots[at];
    if (word >= LH_MISS || (word & LH_WRITES) == 0u) { return; }
    let slot = word & LH_SLOT;
    let bound = max(6., lk_luma(look.key.xyz));
    let sample = light * min(1., bound / max(lk_luma(light), 1e-5));
    let toward = (word & LH_TOWARD) != 0u;
    let seen = min((lh_cells[slot].state & 255u) + 1u, select(LH_KEEP, LH_KEEP_METAL, toward));
    var mean = sample;
    if (seen > 1u) {
        let was = lh_cells[slot].light;
        mean = was + (sample - was) / f32(seen);
    }
    let water = (h.flags & RT_HF_WATER) != 0u;
    let view = h.metal > LH_METAL && !toward;
    lh_cells[slot].light = mean;
    lh_cells[slot].state = select(select(seen, LH_VIEW, view), LH_WATER, water) | (lh_frame() << 8u);
    lh_learned = !(view || water);
}

// `rc_sample_irradiance` at a hit. With a cell it is the mean of a few answers,
// each weighted by its coverage already. Only a ray that its cell chose, or one
// without a cell, is lit in full and gets here.
fn lh_bounce(at: u32, p: vec3f, n: vec3f, v: vec3f) -> vec4f {
    let word = lh_slots[at];
    var held = 0u;
    if (word < LH_MISS) { held = lh_cells[word & LH_SLOT].asked; }
    let asks = held & 255u;
    let age = (lh_frame() - (held >> 8u)) & LH_FRAMES;
    if (asks >= LH_ASKS && age < LH_ASK_REST) { return vec4f(lh_cells[word & LH_SLOT].bounce, 1.); }
    let answer = rc_sample_irradiance(p, n, v);
    if (word >= LH_MISS) { return answer; }
    var mean = answer.rgb * clamp(answer.a, 0., 1.);
    let slot = word & LH_SLOT;
    let seen = min(asks + 1u, LH_ASKS);
    if (seen > 1u) {
        let was = lh_cells[slot].bounce;
        mean = was + (mean - was) / f32(seen);
    }
    lh_cells[slot].bounce = mean;
    lh_cells[slot].asked = seen | (lh_frame() << 8u);
    return vec4f(mean, 1.);
}

// What the finish needs of a ray lit here. One that taught its cell takes the
// cell's mean, like the cell's other rays.
fn lh_keep(at: u32, light: vec3f, open: f32, hit: bool) {
    if (lh_learned) { return; }
    lp_rays[at].rec = RtHitRecord(vec4u(bitcast<vec3u>(light), bitcast<u32>(open)),
        vec4u(LH_LIT | select(0u, 256u, hit), 0u, 0u, 0u));
}
// hit:finish
struct LhAnswer { light: vec3f, open: f32, hit: bool }
fn lh_answer(at: u32) -> LhAnswer {
    let r = lp_rays[at].rec;
    let state = r.hit.x & 255u;
    if (state == RT_REC_TRACED) { return LhAnswer(lh_cells[lh_slots[at] & LH_SLOT].light, 0., true); }
    if (state == LH_LIT) { return LhAnswer(bitcast<vec3f>(r.ids.xyz), bitcast<f32>(r.ids.w), (r.hit.x & 256u) != 0u); }
    if (state == RT_REC_SCREEN) { return LhAnswer(bitcast<vec3f>(r.ids.xyz), 0., true); }
    return LhAnswer(vec3f(0.), 0., false);
}
