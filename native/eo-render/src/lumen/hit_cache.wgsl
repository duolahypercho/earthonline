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
struct LhList {
    hits: atomic<u32>, misses: atomic<u32>,
    stamp: atomic<u32>, writers: atomic<u32>, shared_reads: atomic<u32>, retained_reads: atomic<u32>,
    items: array<u32>,
}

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
    let salt = lh_frame() * 0x9e3779b9u;
    let rank = rt_pcg(lh_ray(at) ^ salt);
    if (rank != 0u) { return rank; }
    // Zero means unclaimed. Swap its rank with the unused all-ones
    // ray ID so two rays can never tie at rank one and both write.
    return rt_pcg(0xffffffffu ^ salt);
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
    var first_free = LH_BUCKET;
    for (var i = 0u; i < LH_BUCKET; i++) {
        let tag = atomicLoad(&lh_tags[key.x + i]);
        if (tag == key.y) { return key.x + i; }
        if (tag == 0u) { first_free = min(first_free,i); }
    }
    // Occupied slots cannot open until the sweep. Skip that prefix
    // on insertion, including the entire second scan of a full bucket.
    for (var i = first_free; i < LH_BUCKET; i++) {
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
    if (state == RT_REC_TRACED) {
        let word = lh_slots[at];
        let slot = word & LH_SLOT;
        // lh:observe
        return LhAnswer(lh_cells[slot].light, 0., true);
    }
    if (state == LH_LIT) { return LhAnswer(bitcast<vec3f>(r.ids.xyz), bitcast<f32>(r.ids.w), (r.hit.x & 256u) != 0u); }
    if (state == RT_REC_SCREEN) { return LhAnswer(bitcast<vec3f>(r.ids.xyz), 0., true); }
    return LhAnswer(vec3f(0.), 0., false);
}
// hit:observe
        // Count the answer at its consumer. The selected ray also reads the
        // mean it just taught. Only a non-writer can reuse an earlier result.
        let now = u32(rt.cam.w) & LH_FRAMES;
        var earlier = 0u;
        if ((word & LH_WRITES) != 0u) {
            earlier = atomicAdd(&lh_list.writers, 1u);
        } else if ((lh_cells[slot].state >> 8u) == now) {
            earlier = atomicAdd(&lh_list.shared_reads, 1u);
        } else {
            earlier = atomicAdd(&lh_list.retained_reads, 1u);
        }
        if (earlier == 0u) { atomicStore(&lh_list.stamp, now + 1u); }
// hit:regions
// (`--hit-cache-regions`) The world in cubes of LR_SIZE metres, hashed. A rested
// cell that is lit again adds how far its new sample is from its mean to its
// cube; cells are lit on frames of their own, so some of a cube's are in every
// frame. A cube whose differences do not cancel is awake: its cells are lit
// every frame and keep few samples. A calm one rests its cells longer, but only
// where it had samples enough to be judged: elsewhere a change would be seen by
// its cells alone, one at a time.
const LR_SIZE: f32 = 4.;
const LR_COUNT: u32 = 32768u;
const LR_HEAD: u32 = 16u;        // words before the records
const LR_WORDS: u32 = 8u;        // e, e2, m, n, cube, awake until, window's start, judged
const LR_NAME: u32 = 0x7fffffffu; // the cube's word: its name...
const LR_SHARED: u32 = 0x80000000u; // ...and whether another cube has written here too
const LR_REST: u32 = 32u;        // frames a calm, judged cube's cells rest
const LR_AWAKE: u32 = 24u;       // frames a cube stays awake
const LR_KEEP: u32 = 3u;         // samples an awake cube's mean holds
const LR_ENOUGH: u32 = 24u;      // samples before a verdict
const LR_FULL: u32 = 640u;       // the sums start again at this many
const LR_WINDOW: u32 = 48u;      // or after this many frames
const LR_TAU: f32 = .08;         // the least change of the mean light that wakes
const LR_Z: f32 = 4.;            // and how far out of the samples' own noise it must be
const LR_REACH: f32 = 8.;        // metres round changed geometry that wake
const LR_JUMP: f32 = .02;        // a turn of the sun in one frame that wakes all
const LR_DRIFT: f32 = .000022;   // a turning sun above this: rest as without regions
const LR_AWAKE_COUNT: u32 = 0u;  // header: awake cubes of the last pass
const LR_REFRESHES: u32 = 1u;    // samples judged
const LR_WAKE_TEST: u32 = 2u;    // wakes by the samples, by changed geometry, of everything
const LR_WAKE_BOX: u32 = 3u;
const LR_WAKE_ALL: u32 = 4u;
const LR_REQUEST: u32 = 5u;      // the processor asks to wake all (a lamp switch, a cut)
const LR_ALL_UNTIL: u32 = 6u;
const LR_RESTING: u32 = 7u;      // this frame's rest
const LR_SUN: u32 = 8u;          // 3 words: the sun of the last frame
const LR_OFF: u32 = 11u;         // (lab) 1: as without the regions
const LR_UNJUDGED: u32 = 12u;    // samples of cubes that could not be judged: they rest as without
@group(2) @binding(39) var<storage, read_write> lr_regions: array<atomic<u32>>;
var<private> lr_is_awake: bool;

fn lr_get(at: u32) -> u32 { return atomicLoad(&lr_regions[at]); }
fn lr_cube(p: vec3f) -> vec3i { return vec3i(floor(p / LR_SIZE)); }
// Ten bits an axis and never zero. Two cubes that share a record wake together.
fn lr_name(c: vec3i) -> u32 {
    let w = vec3u(c) & vec3u(1023u);
    return (w.x | (w.y << 10u) | (w.z << 20u)) + 1u;
}
fn lr_at(c: vec3i) -> u32 { return LR_HEAD + LR_WORDS * (rt_pcg(lr_name(c)) % LR_COUNT); }
fn lr_ahead(until: u32) -> bool {
    let left = (until - lh_frame()) & LH_FRAMES;
    return left != 0u && left <= LR_AWAKE;
}
fn lr_awake(at: u32) -> bool { return lr_ahead(lr_get(at + 5u)) || lr_ahead(lr_get(LR_ALL_UNTIL)); }

// A value in [-1, 1] as a whole number, rounded by chance so that sums are right
// however small the values are.
fn lr_fixed(v: f32, scale: f32, seed: u32) -> u32 {
    return u32(i32(floor(v * scale + f32(rt_pcg(seed) >> 8u) / 16777216.)));
}

// Before `lh_learn`: the sample it is about to add against the mean the cell holds.
fn lr_note(at: u32, p: vec3f, light: vec3f) {
    lr_is_awake = false;
    let word = lh_slots[at];
    if (word >= LH_MISS || (word & LH_WRITES) == 0u || lr_get(LR_OFF) != 0u) { return; }
    let slot = word & LH_SLOT;
    let c = lr_cube(p);
    let r = lr_at(c);
    lr_is_awake = lr_awake(r);
    let seen = lh_cells[slot].state & 255u;
    if (seen < 2u || seen >= LH_WATER) { return; }
    let bound = max(6., lk_luma(look.key.xyz));
    let now = clamp(lk_luma(light) / bound, 0., 1.);
    let was = clamp(lk_luma(lh_cells[slot].light) / bound, 0., 1.);
    let e = now - was;
    let seed = at ^ (lh_frame() * 0x9e3779b9u);
    let name = lr_name(c);
    let held = lr_get(r + 4u);
    if (held == 0u) {
        atomicStore(&lr_regions[r + 4u], name);
    } else if ((held & LR_NAME) != name) {
        atomicOr(&lr_regions[r + 4u], LR_SHARED);
    }
    atomicAdd(&lr_regions[r], lr_fixed(e, 4096., seed));
    atomicAdd(&lr_regions[r + 1u], lr_fixed(e * e, 65536., seed ^ 0x2545f491u));
    atomicAdd(&lr_regions[r + 2u], lr_fixed(was, 4096., seed ^ 0x7f4a7c15u));
    atomicAdd(&lr_regions[r + 3u], 1u);
}

fn lr_keep(keep: u32) -> u32 { return select(keep, LR_KEEP, lr_is_awake); }
// hit:resolve
// `lh_wants` with the cube's say: every frame where it is awake, a long rest where it is calm.
fn lr_wants(state: u32, p: vec3f) -> bool {
    let seen = state & 255u;
    if (lr_get(LR_OFF) != 0u) { return lh_wants(state); }
    if (seen == 0u) { return true; }
    let age = (lh_frame() - (state >> 8u)) & LH_FRAMES;
    let c = lr_cube(p);
    let r = lr_at(c);
    if (seen < LH_QUICK || lr_awake(r)) { return age >= 1u; }
    // the long rest: the record is this cube's alone and judged its last window
    let judged = lr_get(r + 4u) == lr_name(c) && lr_get(r + 7u) != 0u;
    return age >= select(LH_REST, lr_get(LR_RESTING), judged);
}

// Once a frame, before the rays: the frame's number, the sun and the requests.
@compute @workgroup_size(1)
fn lr_begin() {
    let sun = normalize(look.sun.xyz);
    let was = vec3f(bitcast<f32>(lr_get(LR_SUN)), bitcast<f32>(lr_get(LR_SUN + 1u)), bitcast<f32>(lr_get(LR_SUN + 2u)));
    let turned = select(length(sun - was), 0., all(was == vec3f(0.)));
    atomicStore(&lr_regions[LR_SUN], bitcast<u32>(sun.x));
    atomicStore(&lr_regions[LR_SUN + 1u], bitcast<u32>(sun.y));
    atomicStore(&lr_regions[LR_SUN + 2u], bitcast<u32>(sun.z));
    atomicStore(&lr_regions[LR_RESTING], select(LR_REST, LH_REST, turned > LR_DRIFT));
    let asked = lr_get(LR_REQUEST) != 0u;
    atomicStore(&lr_regions[LR_REQUEST], 0u);
    if (asked || turned > LR_JUMP) {
        atomicStore(&lr_regions[LR_ALL_UNTIL], (lh_frame() + LR_AWAKE) & LH_FRAMES);
        atomicAdd(&lr_regions[LR_WAKE_ALL], 1u);
    }
    atomicStore(&lr_regions[LR_AWAKE_COUNT], 0u);
}

fn lr_wake(at: u32) { atomicStore(&lr_regions[at + 5u], (lh_frame() + LR_AWAKE) & LH_FRAMES); }

// Each cube's verdict on what the last frames' samples said, and changed geometry.
@compute @workgroup_size(64)
fn lr_resolve(@builtin(global_invocation_id) item: vec3<u32>) {
    let r = LR_HEAD + LR_WORDS * item.x;
    let held = lr_get(r + 4u);
    if (held == 0u) { return; }
    let name = held & LR_NAME;
    let shared_record = (held & LR_SHARED) != 0u;
    // the cube of that name nearest the eye
    let w = vec3i(vec3u((name - 1u) & 1023u, ((name - 1u) >> 10u) & 1023u, ((name - 1u) >> 20u) & 1023u));
    let eye = lr_cube(rt.cam.xyz);
    let c = eye + ((w - eye + vec3i(512)) & vec3i(1023)) - vec3i(512);
    let lo = vec3f(c) * LR_SIZE - vec3f(LR_REACH);
    let hi = vec3f(c + vec3i(1)) * LR_SIZE + vec3f(LR_REACH);
    for (var i = 0u; i < min(u32(rt_water.lights.w), 4u); i++) {
        // (a shared record does not know where its other cubes are)
        if (shared_record || (all(rt_water.changes[i][0].xyz <= hi) && all(rt_water.changes[i][1].xyz >= lo))) {
            if (!lr_awake(r)) { atomicAdd(&lr_regions[LR_WAKE_BOX], 1u); }
            lr_wake(r);
        }
    }
    let n = lr_get(r + 3u);
    let e = f32(bitcast<i32>(lr_get(r))) / 4096.;
    let e2 = f32(lr_get(r + 1u)) / 65536.;
    let m = f32(lr_get(r + 2u)) / 4096.;
    let moved = n >= LR_ENOUGH && abs(e) > LR_TAU * m && e * e > LR_Z * LR_Z * e2;
    if (moved) {
        atomicAdd(&lr_regions[LR_WAKE_TEST], 1u);
        lr_wake(r);
        // light travels: the cubes beside this one too
        for (var k = 0u; k < 6u; k++) {
            var side = vec3i(0);
            side[k / 2u] = select(-1, 1, (k & 1u) == 1u);
            lr_wake(lr_at(c + side));
        }
    }
    let age = (lh_frame() - lr_get(r + 6u)) & LH_FRAMES;
    if (moved || n >= LR_FULL || age >= LR_WINDOW) {
        let judged = n >= LR_ENOUGH && !shared_record;
        atomicStore(&lr_regions[r + 7u], u32(judged));
        atomicAdd(&lr_regions[select(LR_UNJUDGED, LR_REFRESHES, judged)], n);
        for (var k = 0u; k < 4u; k++) { atomicStore(&lr_regions[r + k], 0u); }
        atomicStore(&lr_regions[r + 6u], lh_frame());
    }
    if (lr_awake(r)) { atomicAdd(&lr_regions[LR_AWAKE_COUNT], 1u); }
}
// hit:cause
// (`--light-by-cause`; light_by_cause.rs) The world in cubes of LB_SIZE metres. The processor
// stamps each cube with what happened near it this frame, a bit a kind of cause. Behind the
// cells' use frames in `lh_used`: a mask a cell (what its hit's cube held), a header (the mode,
// the causes that touch everything, the counts) and the cubes' stamps.
const LB_MASKS: u32 = LH_CELLS;
const LB_HEAD: u32 = 2u * LH_CELLS;
const LB_STAMPS: u32 = 2u * LH_CELLS + 16u;
const LB_CUBES: u32 = 32768u;
const LB_SIZE: f32 = 4.;
const LB_KINDS: u32 = 6u;
const LB_FULL: u32 = 128u;    // in a mask: the cell's mean was full
const LB_RESTART: u32 = 3u;   // samples a restarted mean is taken to hold
const LB_TRICKLE: u32 = 256u; // frames between samples of a full cell that nothing touched
fn lb_mode() -> u32 { return atomicLoad(&lh_used[LB_HEAD]); }
// (light_by_cause.rs `cube` is the same)
fn lb_cube(p: vec3f) -> u32 {
    let c = bitcast<vec3u>(vec3i(floor(p / LB_SIZE)));
    return (c.x * 73856093u ^ c.y * 19349663u ^ c.z * 83492791u) % LB_CUBES;
}
// In `lh_wants`' place. Mode 0: it. Mode 1: it, noting the cube for the count. Mode 2: a
// touched cube's full cells start their means again and are lit this frame; the others rest.
fn lb_wants(slot: u32, p: vec3f, state: u32) -> bool {
    let mode = lb_mode();
    if (mode == 0u) { return lh_wants(state); }
    let seen = state & 255u;
    let causes = atomicLoad(&lh_used[LB_STAMPS + lb_cube(p)]) | atomicLoad(&lh_used[LB_HEAD + 1u]);
    atomicStore(&lh_used[LB_MASKS + slot], causes | select(0u, LB_FULL, seen >= LH_KEEP));
    if (mode == 1u || seen == 0u) { return lh_wants(state); }
    let age = (lh_frame() - (state >> 8u)) & LH_FRAMES;
    if (causes != 0u && seen >= LH_QUICK) {
        lh_cells[slot].state = (state & ~255u) | LB_RESTART;
        lh_cells[slot].asked = 0u;
        return age >= 1u;
    }
    return age >= select(LB_TRICKLE, 1u, seen < LH_QUICK);
}
// A full cell that is to be lit again: in a touched cube or not, and by what.
fn lb_count(slot: u32) {
    if (lb_mode() == 0u) { return; }
    let mask = atomicLoad(&lh_used[LB_MASKS + slot]);
    if ((mask & LB_FULL) == 0u) { return; }
    atomicAdd(&lh_used[LB_HEAD + 2u], 1u);
    if ((mask & 63u) != 0u) { atomicAdd(&lh_used[LB_HEAD + 3u], 1u); }
    for (var k = 0u; k < LB_KINDS; k++) {
        if ((mask & (1u << k)) != 0u) { atomicAdd(&lh_used[LB_HEAD + 4u + k], 1u); }
    }
}
