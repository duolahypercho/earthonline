// One sample per 8x8 block of current opaque depth. The voting window
// uses the same world-aligned cells as the next frame's lookup.
@group(0) @binding(0) var<uniform> receiver: Look;
@group(0) @binding(1) var camera_depth: texture_depth_2d;
struct Requests {
    votes: array<atomic<u32>, 384>,
    samples: array<atomic<u32>, 32>,
}
@group(0) @binding(2) var<storage, read_write> requests: Requests;
@group(0) @binding(3) var page_depth: texture_depth_2d;

// (`--sun-clipmap`) a vote for the page over `xy` at the first level from `level` whose 8x8
// window holds it and whose texel is finer than cascade 0's.
fn vote(xy: vec2f, level: u32) {
    for (var l = level; l < 6u; l++) {
        let span = 1.5 * f32(1u << l);
        if (span / (receiver.lx[59].x - 8.) >= receiver.cascade_bias[0].z) { return; }
        let row = receiver.lx[85u + l / 2u];
        let origin = select(row.xy, row.zw, (l & 1u) != 0u);
        let cell = floor(xy / span) - origin;
        if (all(cell >= vec2f(0.)) && all(cell < vec2f(8.))) {
            atomicAdd(&requests.votes[l * 64u + u32(cell.x) + 8u * u32(cell.y)], 1u);
            return;
        }
    }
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
        let t = max(log2(max(dist * receiver.ao_params.y * interior / 1.5, 1e-6)), 0.);
        if (t >= 5.999) { return; }
        let level = u32(ceil(t));
        vote(xy, level);
        if (t - f32(level) > -0.25) { vote(xy, level + 1u); }
        atomicAdd(&requests.samples[0], 1u);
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
        let word = u32(receiver.lx[63u + i / 16u][i / 4u % 4u]);
        let address = (word >> ((i % 4u) * 4u)) & 15u;
        if (address == 0u) { continue; }
        let slot = address - 1u;
        if ((bitcast<u32>(receiver.lx[59].y) & (1u << slot)) != 0u) {
            sample_mask |= 16u;
            continue;
        }
        sample_mask |= 1u << level;
        let tile = vec2f(f32(slot % 4u), f32(slot / 4u)) * tile_px;
        let uv = fract(grid);
        let at = tile + vec2f(4.) + vec2f(uv.x, 1. - uv.y) * interior;
        if (textureLoad(page_depth, vec2i(at), 0) < 1.) { sample_mask |= 4u; }
        if (textureLoad(page_depth, vec2i(at + vec2f(0., 2. * tile_px)), 0) < 1.) {
            sample_mask |= 8u;
        }
    }
    // Count a screen sample once, including the two-level blend band.
    atomicAdd(&requests.samples[sample_mask], 1u);
}

// A scissored far-plane draw clears only one tile, leaving other pages intact.
@vertex
fn clear_page(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    return vec4f(select(-1., 3., id == 1u), select(-1., 3., id == 2u), 1., 1.);
}
