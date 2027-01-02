// One sample per 8x8 block of current opaque depth. The voting window
// uses the same world-aligned cells as the next frame's lookup.
@group(0) @binding(0) var<uniform> receiver: Look;
@group(0) @binding(1) var camera_depth: texture_depth_2d;
struct Requests {
    votes: array<atomic<u32>, 384>,
    samples: array<atomic<u32>, 32>,
    clip_reads: atomic<u32>,
    clip_repeats: atomic<u32>,
}
@group(0) @binding(2) var<storage, read_write> requests: Requests;
@group(0) @binding(3) var page_depth: texture_depth_2d;

// Same address packing and overflow fallback as lk_virtual_page. Check
// unbiased receiver depth only, before material bias and shadow filtering.
fn sample_page(i: u32, grid: vec2f, base: u32, tier: u32) -> u32 {
    let word = u32(receiver.lx[base + i / 16u][i / 4u % 4u]);
    let address = (word >> ((i % 4u) * 4u)) & 15u;
    if (address == 0u) { return 0u; }
    let slot = address - 1u;
    if ((bitcast<u32>(receiver.lx[59].y) & (1u << slot)) != 0u) { return 16u; }
    let tile_px = receiver.lx[59].x;
    let tile = vec2f(f32(slot % 4u), f32(slot / 4u)) * tile_px;
    let uv = fract(grid);
    let at = tile + vec2f(4.) + vec2f(uv.x, 1. - uv.y) * (tile_px - 8.);
    var mask = tier;
    if (textureLoad(page_depth, vec2i(at), 0) < 1.) { mask |= 4u; }
    if (textureLoad(page_depth, vec2i(at + vec2f(0., 2. * tile_px)), 0) < 1.) {
        mask |= 8u;
    }
    return mask;
}

// Vote for the finest eligible window and, in the blend band, the next.
// Search for resident depth even when those requests missed. Like
// lk_clip_shadow, a coarser fallback already answers both sides of a blend.
fn clip_feedback(xy: vec2f, level: u32, blend: bool) -> u32 {
    var vote = true;
    var mask = 0u;
    var reads = 0u;
    var levels = 0u;
    for (var l = level; l < 6u; l++) {
        let span = 1.5 * f32(1u << l);
        if (span / (receiver.lx[59].x - 8.) >= receiver.cascade_bias[0].z) { break; }
        let row = receiver.lx[85u + l / 2u];
        let origin = select(row.xy, row.zw, (l & 1u) != 0u);
        let grid = xy / span;
        let cell = floor(grid) - origin;
        if (any(cell < vec2f(0.)) || any(cell >= vec2f(8.))) { continue; }
        let i = l * 64u + u32(cell.x) + 8u * u32(cell.y);
        if (vote) {
            atomicAdd(&requests.votes[i], 1u);
            vote = blend && l == level;
        }
        reads++;
        levels |= 1u << l;
        let hit = sample_page(i, grid, 88u, select(2u, 1u, l == level));
        mask |= hit;
        if ((hit & 3u) != 0u && !(blend && l == level)) { break; }
    }
    if (reads != 0u) {
        atomicAdd(&requests.clip_reads, reads);
        let repeats = reads - countOneBits(levels);
        if (repeats != 0u) { atomicAdd(&requests.clip_repeats, repeats); }
    }
    return mask;
}

@compute @workgroup_size(8, 8)
fn request_pages(@builtin(global_invocation_id) tid: vec3u) {
    let px = tid.xy * 8u + 4u;
    let dims = vec2u(vec2f(receiver.lx[60].w, receiver.lx[61].w));
    if (any(px >= dims)) { return; }
    let depth = textureLoad(camera_depth, vec2i(px), 0);
    if (depth <= 0.) { return; }
    let ndc = (vec2f(px) + 0.5) / vec2f(dims) * vec2f(2., -2.) + vec2f(-1., 1.);
    let h = receiver.inv_view_proj * vec4f(ndc, depth, 1.);
    let rel = h.xyz / h.w;
    let dist = length(rel);
    // (`--sun-clipmap`) its first span is under 2 m
    let clip_on = receiver.lx[59].z < 2.;
    if (!clip_on && dist > 18.) { return; }
    let p = rel + receiver.cam_pos.xyz;
    let xy = vec2f(dot(p, receiver.lx[60].xyz), dot(p, receiver.lx[61].xyz));
    // Check the table that was actually drawn in this submission. This
    // sample has no surface normal or material. It can establish mapped
    // depth coverage, not the final biased PCF or traced sun visibility.
    let vd = dot(rel, receiver.cam_fwd.xyz);
    let clip = receiver.cascade_vp[0] * vec4f(p, 1.);
    let guard = 8. / f32(textureDimensions(page_depth).x);
    let candidate = receiver.key_dir.w > 0. && vd >= 0. && vd <= receiver.cascade_split.x
        && (clip_on || dist < 18.) && all(abs(clip.xy) <= vec2f(1. - guard)) && clip.z > 0. && clip.z < 1.;
    // Never displace a reachable page with a receiver that the sun pass
    // must hand to a cascade (or that has no directional light).
    if (!candidate) { return; }
    let tile_px = receiver.lx[59].x;
    let interior = tile_px - 8.;
    var sample_mask = 0u;
    if (clip_on) {
        // the level one pixel asks for, and the next in the blend band (look_light.wgsl `lk_clip_shadow`)
        let t = log2(max(dist * receiver.ao_params.y * interior / 1.5, 1e-6));
        let level = u32(ceil(max(t, 0.)));
        if (level >= 6u) { return; }
        let coverage = clip_feedback(xy, level, t - f32(level) > -0.25);
        atomicAdd(&requests.samples[coverage], 1u);
        return;
    }
    for (var level = 0u; level < 2u; level++) {
        let far = level == 1u;
        if ((far && dist < 7.) || (!far && dist >= 9.)) { continue; }
        let span = select(receiver.lx[59].z, receiver.lx[59].w, far);
        // lk_virtual_page rejects a texel no finer than C0 before the
        // address lookup. Requesting it would steal one of eight slots.
        if (span / interior >= receiver.cascade_bias[0].z) { continue; }
        let origin = select(receiver.lx[62].xy, receiver.lx[62].zw, far);
        let grid = xy / span;
        let cell = floor(grid) - origin;
        if (any(cell < vec2f(0.)) || any(cell >= vec2f(8.))) { continue; }
        let i = level * 64u + u32(cell.x) + 8u * u32(cell.y);
        atomicAdd(&requests.votes[i], 1u);
        sample_mask |= sample_page(i, grid, 63u, 1u << level);
    }
    // Count a screen sample once, including the two-level blend band.
    atomicAdd(&requests.samples[sample_mask], 1u);
}

// A scissored far-plane draw clears only one tile, leaving other pages intact.
@vertex
fn clear_page(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    return vec4f(select(-1., 3., id == 1u), select(-1., 3., id == 2u), 1., 1.);
}
