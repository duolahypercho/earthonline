// (`--probe-aim-rays`; aim.rs) A probe's rays go where its last frame was bright.
// The direction map's 64 cells are 16 blocks of 2 x 2. A block whose read cells
// all carried little shares one ray; what that saves goes to the brightest
// cells, at most four each. A probe never traces more rays than it did.
//
// A plan per probe: 64 slot words (a ray: its cell, its quarter) and 64 cell
// words (the slots that hold the cell's value: first, count, shared).
const PA_NONE: u32 = 0xffffffffu;
const PA_WORDS: u32 = 128u;
const PA_MULTI: u32 = 256u;
const PA_SHARED: u32 = 512u;
@group(2) @binding(41) var<storage, read_write> pa_plan: array<u32>;

fn pa_probe(tile: vec2u) -> u32 {
    return tile.y * lp_grid(rt.size.zw).x + tile.x;
}

// `lp_direction` for a point of the cell; (.5, .5) is its own.
fn pa_direction_in(cell: u32, offset: vec2f) -> vec3f {
    let uv = (vec2f(vec2u(cell % 8u, cell / 8u)) + offset) * .25 - 1.;
    let d = 1. - (abs(uv.x) + abs(uv.y));
    let r = 1. - abs(d);
    var phi = 0.;
    if (r != 0.) {
        phi = (LK_PI * .25) * ((abs(uv.y) - abs(uv.x)) / r + 1.);
    }
    let f = r * sqrt(2. - r * r);
    return vec3f(f * sign(uv.x) * abs(cos(phi)), f * sign(uv.y) * abs(sin(phi)), sign(d) * (1. - r * r));
}
// pa:rays
fn pa_ray(gid: vec2u) -> u32 {
    let tile = gid / 8u;
    return pa_plan[pa_probe(tile) * PA_WORDS + (gid.y % 8u) * 8u + gid.x % 8u];
}

// The frame's point of the cell, or of the quarter of it: the quarters of a
// cell have equal solid angles, so their mean is the cell's.
fn pa_direction(word: u32) -> vec3f {
    var offset = PA_OFFSET;
    if ((word & PA_MULTI) != 0u) {
        let q = (word >> 6u) & 3u;
        offset = (vec2f(vec2u(q & 1u, q >> 1u)) + offset) * .5;
    }
    return pa_direction_in(word & 63u, offset);
}
// pa:passes
// World position, frame, normal and active viewport, then the 64 cells.
// The host supplies the stride used for both sets of guide buffers.
const PA_GUIDE: u32 = PA_GUIDE_WORDS;
const PA_LIGHT: u32 = PA_GUIDE - 64u;
@group(2) @binding(42) var<storage, read_write> pa_before: array<f32>;
@group(2) @binding(43) var<storage, read_write> pa_after: array<f32>;
@group(2) @binding(44) var pa_slots: texture_2d<f32>;
// rays, the rays of the even plan, shared blocks, cells with more than one
// ray, probes, probes without a last frame
@group(2) @binding(45) var<storage, read_write> pa_counts: array<atomic<u32>, 6>;
const PA_DIM: f32 = .5;    // a block shares when no read cell is above this share of the mean
const PA_LEAST: f32 = .05; // the least cosine a cell's weight takes
const PA_FLOOR: f32 = .01; // a shared ray's chance of a cell below the probe's surface

// The probe of the last frame that stood where this one stands, or PA_NONE.
fn pa_held(world: vec3f, n: vec3f, vd: f32) -> u32 {
    let frame = u32(rt.cam.w);
    if (!(rt.prev_cam.w > .5) || frame <= 1u) { return PA_NONE; }
    let clip = rt.prev_vp * vec4f(world, 1.);
    if (!(clip.w > 1e-4)) { return PA_NONE; }
    let uv = vec2f(clip.x / clip.w * .5 + .5, .5 - clip.y / clip.w * .5);
    if (any(uv < vec2f(0.)) || any(uv >= vec2f(1.))) { return PA_NONE; }
    let pixel = uv * vec2f(rt.size.zw);
    let base = vec2i(floor((pixel - vec2f(lp_jitter(frame - 1u))) / 16.));
    let last = vec2i(lp_grid(rt.size.zw)) - 1;
    var best = PA_NONE;
    // In a low-resolution view even a stationary plane moves farther
    // between jittered rays than the metric radius. Include half a tile
    // on each axis at this depth. Keep the normal and plane vetoes below.
    let rows = transpose(rt.prev_vp);
    let scale = vec2f(length(rows[0].xyz), length(rows[1].xyz));
    let half_tile = 16. * clip.w / max(vec2f(rt.size.zw) * scale, vec2f(1e-4));
    var near2 = max(dot(half_tile, half_tile), max(.0016 * vd * vd, .04));
    for (var k = 0; k < 4; k++) {
        let t = clamp(base + vec2i(k & 1, k >> 1u), vec2i(0), last);
        let at = pa_probe(vec2u(t)) * PA_GUIDE;
        if (pa_before[at + 3u] != f32(frame - 1u)) { continue; }
        // The previous grid may have a different stride even inside the same
        // allocation. A matching world position can also be the reverse face.
        let size = vec2f(pa_before[at + 7u], pa_before[at + 8u]);
        if (any(size != vec2f(rt.size.zw))) { continue; }
        let prior_n = vec3f(pa_before[at + 4u], pa_before[at + 5u], pa_before[at + 6u]);
        if (!(dot(prior_n, n) > 0.)) { continue; }
        let d = vec3f(pa_before[at], pa_before[at + 1u], pa_before[at + 2u]) - world;
        let separation = max(abs(dot(d, n)), abs(dot(d, prior_n)));
        let d2 = dot(d, d);
        if (separation < max(.02 * vd, .1) && d2 < near2) {
            near2 = d2;
            best = at;
        }
    }
    return best;
}

fn pa_block_cell(block: u32, k: u32) -> u32 {
    return (block / 4u) * 16u + (block % 4u) * 2u + (k / 2u) * 8u + k % 2u;
}

fn pa_make(tile: vec2u, mask: vec2u) {
    let frame = u32(rt.cam.w);
    let probe = pa_probe(tile);
    let out = probe * PA_WORDS;
    let guide = probe * PA_GUIDE;
    let px = lp_pixel(tile, rt.size.zw, frame);
    let gn = textureLoad(rt_gb_n, px, 0);
    let c = rt_pos(px);
    let vd = dot(c.xyz, rt.fwd.xyz);
    // Match the Earth probe trace and receiver: RGB10A2 code one
    // carries a live person and must have its own ray plan.
    if (!(gn.a >= .25 && c.w > 0. && vd > 0. && vd < rt.fade.y)) {
        pa_after[guide + 3u] = -1.;
        // no probe: an empty plan, not the last one's or the fresh buffer's zeros
        // (which read as 64 rays)
        for (var i = 0u; i < 64u; i++) {
            pa_plan[out + i] = PA_NONE;
            pa_plan[out + 64u + i] = 0u;
        }
        return;
    }
    let n = normalize(gn.xyz * 2. - 1.);
    let world = c.xyz + rt.cam.xyz;
    let held = pa_held(world, n, vd);
    pa_after[guide] = world.x;
    pa_after[guide + 1u] = world.y;
    pa_after[guide + 2u] = world.z;
    pa_after[guide + 3u] = f32(frame);
    pa_after[guide + 4u] = n.x;
    pa_after[guide + 5u] = n.y;
    pa_after[guide + 6u] = n.z;
    pa_after[guide + 7u] = f32(rt.size.z);
    pa_after[guide + 8u] = f32(rt.size.w);
    PA_SET_CLASS
    var read: array<bool, 64>;
    var weight: array<f32, 64>;
    var cosine: array<f32, 64>;
    var reads = 0u;
    var total = 0.;
    for (var i = 0u; i < 64u; i++) {
        var before = 0.;
        if (held != PA_NONE) { before = pa_before[held + PA_LIGHT + i]; }
        pa_after[guide + PA_LIGHT + i] = .7 * before;
        read[i] = (mask[i / 32u] & (1u << (i % 32u))) != 0u;
        cosine[i] = dot(n, pa_direction_in(i, PA_OFFSET));
        weight[i] = select(0., before * max(cosine[i], PA_LEAST), read[i]);
        reads += u32(read[i]);
        total += weight[i];
    }
    atomicAdd(&pa_counts[1], reads);
    atomicAdd(&pa_counts[4], 1u);
    if (held == PA_NONE) { atomicAdd(&pa_counts[5], 1u); }
    // With nothing known, the even plan: each read cell's ray in its own slot.
    if (!(total > 0.)) {
        for (var i = 0u; i < 64u; i++) {
            pa_plan[out + i] = select(PA_NONE, i, read[i]);
            pa_plan[out + 64u + i] = select(0u, i | 64u, read[i]);
        }
        atomicAdd(&pa_counts[0], reads);
        return;
    }
    let dim = PA_DIM * total / f32(reads);
    var shares = 0u; // a bit a block
    var shared_reads = 0u;
    var shared_blocks = 0u;
    for (var b = 0u; b < 16u; b++) {
        var m = 0u;
        var low = true;
        for (var k = 0u; k < 4u; k++) {
            let i = pa_block_cell(b, k);
            if (read[i]) {
                m++;
                low = low && weight[i] <= dim;
            }
        }
        // only what the other cells can still take (three more rays each)
        if (low && m > 1u && shared_reads + m - shared_blocks - 1u <= 3u * (reads - shared_reads - m)) {
            shares |= 1u << b;
            shared_reads += m;
            shared_blocks++;
        }
    }
    var extra: array<u32, 64>;
    var freed = shared_reads - shared_blocks;
    while (freed > 0u) {
        var best = PA_NONE;
        var most = 0.;
        for (var i = 0u; i < 64u; i++) {
            let block = (i / 16u) * 4u + (i % 8u) / 2u;
            if (extra[i] == 0u && (shares & (1u << block)) == 0u && weight[i] > most) {
                most = weight[i];
                best = i;
            }
        }
        if (best == PA_NONE) { break; }
        extra[best] = min(3u, freed);
        freed -= extra[best];
    }
    var next = 0u;
    var multi = 0u;
    for (var i = 0u; i < 64u; i++) { pa_plan[out + 64u + i] = 0u; }
    for (var b = 0u; b < 16u; b++) {
        if ((shares & (1u << b)) != 0u) {
            // One ray for the block, its cell taken by the cosine at the probe:
            // the block's four values then add up, on average, to what four
            // rays would have given.
            var sum = 0.;
            for (var k = 0u; k < 4u; k++) {
                let i = pa_block_cell(b, k);
                if (read[i]) { sum += max(cosine[i], 0.) + PA_FLOOR; }
            }
            var left = rt_rand2(tile * 16u + b, frame, 0x71a3u).x * sum;
            var taken = false;
            for (var k = 0u; k < 4u; k++) {
                let i = pa_block_cell(b, k);
                if (!read[i]) { continue; }
                pa_plan[out + 64u + i] = next | 64u | PA_SHARED;
                if (!taken) {
                    pa_plan[out + next] = i;
                    left -= max(cosine[i], 0.) + PA_FLOOR;
                    taken = left < 0.;
                }
            }
            next++;
            continue;
        }
        for (var k = 0u; k < 4u; k++) {
            let i = pa_block_cell(b, k);
            if (!read[i]) { continue; }
            let count = 1u + extra[i];
            let first = u32(rt_rand2(tile * 64u + i, frame, 0x2c95u).x * 4.);
            for (var j = 0u; j < count; j++) {
                pa_plan[out + next + j] = i | (((first + j) & 3u) << 6u) | select(0u, PA_MULTI, count > 1u);
            }
            pa_plan[out + 64u + i] = next | (count << 6u);
            next += count;
            multi += u32(count > 1u);
        }
    }
    atomicAdd(&pa_counts[0], next);
    atomicAdd(&pa_counts[2], shared_blocks);
    atomicAdd(&pa_counts[3], multi);
    for (var i = next; i < 64u; i++) { pa_plan[out + i] = PA_NONE; }
}

@compute @workgroup_size(8, 8)
fn pa_plan_all(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) { pa_make(group.xy, vec2u(0xffffffffu)); }
}

// (`--lumen-probe-cull`) only the directions a receiver reads
@compute @workgroup_size(8, 8)
fn pa_plan_read(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    lp_cull_mask(group.xy, lane);
    if (lane == 0u) { pa_make(group.xy, vec2u(atomicLoad(&lp_cull_bits[0]), atomicLoad(&lp_cull_bits[1]))); }
}

// The rays' answers, by slot, into the atlas, by cell. One group a traced probe.
@compute @workgroup_size(8, 8)
fn pa_resolve(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let listed = lp_probes.items[group.x];
    let tile = vec2u(listed & 0xffffu, listed >> 16u);
    let probe = pa_probe(tile);
    let info = pa_plan[probe * PA_WORDS + 64u + lane];
    let count = (info >> 6u) & 7u;
    let hp = vec2i(tile * 8u + vec2u(lane % 8u, lane / 8u));
    // the filter's alpha: the open share, minus a hit's distance, or unread
    let noted = rt.jitter.x >= 1.;
    if (count == 0u) {
        textureStore(rt_out_a, hp, vec4f(0., 0., 0., select(0., -60000., noted)));
        return;
    }
    var colour = vec3f(0.);
    var open = 0.;
    var far = 0.;
    var hits = 0.;
    for (var j = 0u; j < count; j++) {
        let slot = (info & 63u) + j;
        let v = textureLoad(pa_slots, vec2i(tile * 8u + vec2u(slot % 8u, slot / 8u)), 0);
        colour += v.rgb;
        open += max(v.a, 0.);
        if (v.a < 0.) {
            far += v.a;
            hits += 1.;
        }
    }
    colour /= f32(count);
    var alpha = open / f32(count);
    if (noted && alpha <= 0. && hits > 0.) { alpha = far / hits; }
    textureStore(rt_out_a, hp, vec4f(colour, alpha));
    let at = probe * PA_GUIDE + PA_LIGHT + lane;
    pa_after[at] = max(pa_after[at], lk_luma(colour));
}
